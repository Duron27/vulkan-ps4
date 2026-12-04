/*
 * vk_ps4_descriptor.c — Vulkan descriptor sets over GNM user-data registers.
 *
 * Vulkan descriptor sets map to GNM user-data register slots:
 *   VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER   → GnmBuffer (Vsharp, 4 regs)
 *   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER   → GnmBuffer (Vsharp, 4 regs)
 *   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE    → GnmTexture (Tsharp, 8 regs)
 *   VK_DESCRIPTOR_TYPE_STORAGE_IMAGE    → GnmTexture (Tsharp, 8 regs)
 *   VK_DESCRIPTOR_TYPE_SAMPLER          → GnmSampler (Ssharp, 4 regs)
 *   VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER → Tsharp + Ssharp
 *   VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER   → GnmBuffer (Vsharp)
 *   VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER   → GnmBuffer (Vsharp)
 *
 * The shader binary's GnmInputUsageSlot table (embedded by psbc) maps
 * Vulkan binding numbers (apislot) to GNM user-data registers
 * (startregister). At CmdBindDescriptorSets, we iterate the pipeline's
 * slot tables and emit Set*UserData PM4 commands.
 */

#include "vk_ps4_internal.h"
#include <string.h>
#include <stdio.h>

/* === Descriptor set layout === */
/* (Already implemented in vk_ps4_pipeline.c) */

/* === Descriptor pool === */
/* (Already implemented in vk_ps4_pipeline.c) */

/* === Descriptor set allocation === */
/* (Already implemented in vk_ps4_pipeline.c — but we need to initialize
 * the binding storage here. See vk_ps4_AllocateDescriptorSets below. */

/* === Helper: get GnmShaderStage from Vulkan bind point === */
static GnmShaderStage vk_bind_point_to_gnm_stage(VkPipelineBindPoint bp) {
    switch (bp) {
    case VK_PIPELINE_BIND_POINT_GRAPHICS: return GNM_STAGE_VS;
    case VK_PIPELINE_BIND_POINT_COMPUTE:  return GNM_STAGE_CS;
    default: return GNM_STAGE_VS;
    }
}

/* === Helper: find a binding in a descriptor set by Vulkan binding number === */
static VkPs4DescriptorBinding *find_binding(VkPs4DescriptorSet *set, uint32_t binding) {
    if (!set) return NULL;
    for (uint32_t i = 0; i < set->binding_count; i++) {
        if (set->bindings[i].binding_number == binding)
            return &set->bindings[i];
    }
    return NULL;
}

/* === Helper: allocate resource arrays for a binding === */
static VkResult alloc_binding_resources(VkPs4DescriptorBinding *b,
                                        const VkAllocationCallbacks *alloc) {
    if (b->count == 0) return VK_SUCCESS;
    switch (b->type) {
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
    case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
    case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
        b->buffers = vk_ps4_alloc_zero(alloc, b->count * sizeof(GnmBuffer), 16);
        b->textures = NULL;
        b->samplers = NULL;
        if (!b->buffers) return VK_ERROR_OUT_OF_HOST_MEMORY;
        break;
    case VK_DESCRIPTOR_TYPE_SAMPLER:
        b->samplers = vk_ps4_alloc_zero(alloc, b->count * sizeof(GnmSampler), 16);
        b->buffers = NULL;
        b->textures = NULL;
        if (!b->samplers) return VK_ERROR_OUT_OF_HOST_MEMORY;
        break;
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
    case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
        b->textures = vk_ps4_alloc_zero(alloc, b->count * sizeof(GnmTexture), 16);
        b->buffers = NULL;
        b->samplers = NULL;
        if (!b->textures) return VK_ERROR_OUT_OF_HOST_MEMORY;
        break;
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        b->textures = vk_ps4_alloc_zero(alloc, b->count * sizeof(GnmTexture), 16);
        if (!b->textures) return VK_ERROR_OUT_OF_HOST_MEMORY;
        b->samplers = vk_ps4_alloc_zero(alloc, b->count * sizeof(GnmSampler), 16);
        if (!b->samplers) {
            vk_ps4_free(alloc, b->textures);
            b->textures = NULL;
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        b->buffers = NULL;
        break;
    default:
        /* Unsupported descriptor type */
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    return VK_SUCCESS;
}

/* === Helper: free resource arrays for a binding === */
static void free_binding_resources(VkPs4DescriptorBinding *b,
                                   const VkAllocationCallbacks *alloc) {
    if (b->buffers) { vk_ps4_free(alloc, b->buffers); b->buffers = NULL; }
    if (b->textures) { vk_ps4_free(alloc, b->textures); b->textures = NULL; }
    if (b->samplers) { vk_ps4_free(alloc, b->samplers); b->samplers = NULL; }
}

/* === Helper: build a GnmBuffer from a VkDescriptorBufferInfo === */
static void build_buffer_descriptor(GnmBuffer *gnm_buf, VkPs4Buffer *vk_buf,
                                     VkDeviceSize offset, VkDeviceSize range,
                                     VkDescriptorType desc_type) {
    if (!vk_buf || !vk_buf->memory || !vk_buf->memory->gnm_mem.mapped) {
        memset(gnm_buf, 0, sizeof(*gnm_buf));
        return;
    }

    void *gpu_addr = (char *)vk_buf->memory->gnm_mem.mapped +
                     vk_buf->memory_offset + offset;

    /* Use sceGnmCreateConstBuffer as a base for UBOs, or create a raw
     * buffer for SSBOs. For MVP, both use the same const buffer path. */
    uint32_t size;
    if (range == VK_WHOLE_SIZE) {
        if (offset > vk_buf->create_info.size) {
            memset(gnm_buf, 0, sizeof(*gnm_buf));
            return;
        }
        size = (uint32_t)(vk_buf->create_info.size - offset);
    } else {
        size = (uint32_t)range;
    }

    *gnm_buf = sceGnmCreateConstBuffer(gpu_addr, size);

    /* psbc shaders are compiled by ACO, which addresses every UBO/SSBO as a
     * raw byte buffer (RADV's layout): stride 0 and NUM_RECORDS in bytes.
     * GNM's const-buffer layout (stride 16, records = size/16) makes the
     * bounds check cut reads off after size/16 bytes. */
    (void)desc_type;
    gnm_buf->stride = 0;
    gnm_buf->numrecords = size;
}

/* === Helper: build a GnmSampler from VkSamplerCreateInfo fields === */
static void build_sampler_descriptor(GnmSampler *s, const VkSamplerCreateInfo *ci) {
    memset(s, 0, sizeof(*s));

    /* Clamp modes — GnmTexClamp enum values are non-sequential. */
    static const GnmTexClamp vk_to_gnm_clamp[] = {
        [VK_SAMPLER_ADDRESS_MODE_REPEAT] = GNM_TEX_CLAMP_WRAP,
        [VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT] = GNM_TEX_CLAMP_MIRROR,
        [VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE] = GNM_TEX_CLAMP_CLAMP_LAST_TEXEL,
        [VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER] = GNM_TEX_CLAMP_CLAMP_BORDER,
        [VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE] = GNM_TEX_CLAMP_MIRROR_ONCE_LAST_TEXEL,
    };
    if (ci->addressModeU < sizeof(vk_to_gnm_clamp)/sizeof(vk_to_gnm_clamp[0]))
        s->clampx = vk_to_gnm_clamp[ci->addressModeU];
    if (ci->addressModeV < sizeof(vk_to_gnm_clamp)/sizeof(vk_to_gnm_clamp[0]))
        s->clampy = vk_to_gnm_clamp[ci->addressModeV];
    if (ci->addressModeW < sizeof(vk_to_gnm_clamp)/sizeof(vk_to_gnm_clamp[0]))
        s->clampz = vk_to_gnm_clamp[ci->addressModeW];

    /* Filter modes — GnmFilter: POINT=0, BILINEAR=1, ANISO_POINT=2, ANISO_BILINEAR=3.
     * When anisotropy is enabled, use ANISO_* variants. */
    s->filtermode = 0; /* 0 = sync, 1 = async */
    if (ci->anisotropyEnable) {
        s->xymagfilter = (ci->magFilter == VK_FILTER_LINEAR)
            ? GNM_FILTER_ANISO_BILINEAR : GNM_FILTER_ANISO_POINT;
        s->xyminfilter = (ci->minFilter == VK_FILTER_LINEAR)
            ? GNM_FILTER_ANISO_BILINEAR : GNM_FILTER_ANISO_POINT;
    } else {
        s->xymagfilter = (ci->magFilter == VK_FILTER_LINEAR)
            ? GNM_FILTER_BILINEAR : GNM_FILTER_POINT;
        s->xyminfilter = (ci->minFilter == VK_FILTER_LINEAR)
            ? GNM_FILTER_BILINEAR : GNM_FILTER_POINT;
    }
    /* GnmMipFilter: NONE=0, POINT=1, LINEAR=2 */
    if (ci->mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR) {
        s->mipfilter = GNM_MIPFILTER_LINEAR;
    } else {
        s->mipfilter = GNM_MIPFILTER_POINT;
    }

    /* LOD — clamp to non-negative for min/max LOD. lodbias is s4.10 fixed-point. */
    float min_lod = ci->minLod > 0.0f ? ci->minLod : 0.0f;
    float max_lod = ci->maxLod > 0.0f ? ci->maxLod : 0.0f;
    s->minlod = (uint32_t)(min_lod * 256.0f) & 0xFFF;
    s->maxlod = (uint32_t)(max_lod * 256.0f) & 0xFFF;
    /* lodbias is a signed 14-bit s4.10 fixed-point (10 fractional bits → scale 1024). */
    int32_t bias = (int32_t)(ci->mipLodBias * 1024.0f);
    s->lodbias = (uint32_t)(bias & 0x3FFF);

    /* Anisotropic filtering — GNM maxanisoratio is a 3-bit index:
     * 0=1x, 1=2x, 2=4x, 3=8x, 4=16x. */
    if (ci->anisotropyEnable) {
        float a = ci->maxAnisotropy;
        if (a >= 16.0f) s->maxanisoratio = 4;
        else if (a >= 8.0f) s->maxanisoratio = 3;
        else if (a >= 4.0f) s->maxanisoratio = 2;
        else if (a >= 2.0f) s->maxanisoratio = 1;
        else s->maxanisoratio = 0;
    }

    /* Compare */
    if (ci->compareEnable) {
        /* Map VkCompareOp to GNM depth compare function.
         * GNM uses the same encoding as VkCompareOp (0=NEVER, 1=LESS, etc.) */
        static const uint32_t vk_to_gnm_compare[] = {
            [VK_COMPARE_OP_NEVER] = 0,
            [VK_COMPARE_OP_LESS] = 1,
            [VK_COMPARE_OP_EQUAL] = 2,
            [VK_COMPARE_OP_LESS_OR_EQUAL] = 3,
            [VK_COMPARE_OP_GREATER] = 4,
            [VK_COMPARE_OP_NOT_EQUAL] = 5,
            [VK_COMPARE_OP_GREATER_OR_EQUAL] = 6,
            [VK_COMPARE_OP_ALWAYS] = 7,
        };
        if (ci->compareOp < sizeof(vk_to_gnm_compare)/sizeof(vk_to_gnm_compare[0]))
            s->depthcomparefunc = vk_to_gnm_compare[ci->compareOp];
    } else {
        s->depthcomparefunc = 7; /* ALWAYS — no comparison */
    }

    /* Border color — GnmBorderColor: TRANS_BLACK=0, OPAQUE_BLACK=1, OPAQUE_WHITE=2. */
    if (ci->addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
        ci->addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
        ci->addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER) {
        switch (ci->borderColor) {
        case VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK:
        case VK_BORDER_COLOR_INT_TRANSPARENT_BLACK:
            s->bordercolortype = GNM_BORDER_COLOR_TRANS_BLACK;
            break;
        case VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE:
        case VK_BORDER_COLOR_INT_OPAQUE_WHITE:
            s->bordercolortype = GNM_BORDER_COLOR_OPAQUE_WHITE;
            break;
        case VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK:
        case VK_BORDER_COLOR_INT_OPAQUE_BLACK:
        default:
            s->bordercolortype = GNM_BORDER_COLOR_OPAQUE_BLACK;
            break;
        }
    }

    /* Force normalized coordinates (Vulkan always uses normalized) */
    s->forceunormalized = 0;
}

/* === vkUpdateDescriptorSets === */
VKAPI_ATTR void VKAPI_CALL
vk_ps4_UpdateDescriptorSets(VkDevice device, uint32_t descriptorWriteCount,
                            const VkWriteDescriptorSet *pDescriptorWrites,
                            uint32_t descriptorCopyCount,
                            const VkCopyDescriptorSet *pDescriptorCopies) {
    VK_PS4_PROF(DESC);
    if (!device) return;
    VkPs4Device *dev = (VkPs4Device *)device;
    const VkAllocationCallbacks *alloc = &dev->allocator;

    /* Process writes (Vulkan allows a single write to spill across consecutive
     * bindings in binding-number order when descriptorCount > b->count). */
    for (uint32_t i = 0; i < descriptorWriteCount; i++) {
        const VkWriteDescriptorSet *w = &pDescriptorWrites[i];
        VkPs4DescriptorSet *set = (VkPs4DescriptorSet *)w->dstSet;
        if (!set) continue;

        uint32_t cur_binding = w->dstBinding;
        uint32_t dst_start = w->dstArrayElement;
        uint32_t remaining = w->descriptorCount;
        uint32_t src_off = 0;

        while (remaining > 0) {
            VkPs4DescriptorBinding *b = find_binding(set, cur_binding);
            if (!b) break;
            if (b->count == 0) {
                cur_binding++;
                dst_start = 0;
                continue;
            }
            if (dst_start >= b->count) {
                dst_start -= b->count;
                cur_binding++;
                continue;
            }

            if (!b->resources_allocated) {
                if (alloc_binding_resources(b, alloc) != VK_SUCCESS) {
                    break;
                }
                b->resources_allocated = true;
            }

            uint32_t count = b->count - dst_start;
            if (count > remaining) count = remaining;

            /* Use b->type (layout-declared type) for the switch, not w->descriptorType.
             * This prevents NULL deref if a second write uses a different type. */
            switch (b->type) {
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
                for (uint32_t j = 0; j < count; j++) {
                    const VkDescriptorBufferInfo *bi = &w->pBufferInfo[src_off + j];
                    VkPs4Buffer *vk_buf = (VkPs4Buffer *)bi->buffer;
                    if (!vk_buf) {
                        memset(&b->buffers[dst_start + j], 0, sizeof(GnmBuffer));
                        continue;
                    }
                    build_buffer_descriptor(&b->buffers[dst_start + j], vk_buf,
                                            bi->offset, bi->range, b->type);
                }
                break;
            }
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
                for (uint32_t j = 0; j < count; j++) {
                    const VkDescriptorImageInfo *ii = &w->pImageInfo[src_off + j];
                    VkPs4ImageView *view = (VkPs4ImageView *)ii->imageView;
                    if (view && view->image) {
                        b->textures[dst_start + j] = view->gnm_view;
                    } else {
                        memset(&b->textures[dst_start + j], 0, sizeof(GnmTexture));
                    }
                }
                break;
            }
            case VK_DESCRIPTOR_TYPE_SAMPLER: {
                for (uint32_t j = 0; j < count; j++) {
                    const GnmSampler *s = (const GnmSampler *)w->pImageInfo[src_off + j].sampler;
                    if (s) {
                        b->samplers[dst_start + j] = *s;
                    } else {
                        memset(&b->samplers[dst_start + j], 0, sizeof(GnmSampler));
                    }
                }
                break;
            }
            case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: {
                for (uint32_t j = 0; j < count; j++) {
                    const VkDescriptorImageInfo *ii = &w->pImageInfo[src_off + j];
                    VkPs4ImageView *view = (VkPs4ImageView *)ii->imageView;
                    const GnmSampler *s = (const GnmSampler *)ii->sampler;
                    if (view && view->image) {
                        b->textures[dst_start + j] = view->gnm_view;
                    } else {
                        memset(&b->textures[dst_start + j], 0, sizeof(GnmTexture));
                    }
                    if (s) {
                        b->samplers[dst_start + j] = *s;
                    } else {
                        memset(&b->samplers[dst_start + j], 0, sizeof(GnmSampler));
                    }
                }
                break;
            }
            case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
                for (uint32_t j = 0; j < count; j++) {
                    VkPs4BufferView *bv = (VkPs4BufferView *)w->pTexelBufferView[src_off + j];
                    if (bv) {
                        b->buffers[dst_start + j] = bv->gnm_buffer;
                    } else {
                        memset(&b->buffers[dst_start + j], 0, sizeof(GnmBuffer));
                    }
                }
                break;
            }
            default:
                break;
            }

            src_off += count;
            remaining -= count;
            cur_binding++;
            dst_start = 0;
        }
    }

    /* Process copies */
    for (uint32_t i = 0; i < descriptorCopyCount; i++) {
        const VkCopyDescriptorSet *c = &pDescriptorCopies[i];
        VkPs4DescriptorSet *dst = (VkPs4DescriptorSet *)c->dstSet;
        VkPs4DescriptorSet *src = (VkPs4DescriptorSet *)c->srcSet;
        if (!dst || !src) continue;

        VkPs4DescriptorBinding *db = find_binding(dst, c->dstBinding);
        VkPs4DescriptorBinding *sb = find_binding(src, c->srcBinding);
        if (!db || !sb || db->type != sb->type) continue;

        /* Ensure dst resources are allocated */
        if (!db->resources_allocated) {
            if (alloc_binding_resources(db, alloc) != VK_SUCCESS)
                continue;
            db->resources_allocated = true;
        }

        /* Clamp copy count (avoid underflow) */
        uint32_t count = c->descriptorCount;
        if (c->dstArrayElement >= db->count || c->srcArrayElement >= sb->count)
            continue;
        if (c->dstArrayElement + count > db->count)
            count = db->count - c->dstArrayElement;
        if (c->srcArrayElement + count > sb->count)
            count = sb->count - c->srcArrayElement;

        if (db->buffers && sb->buffers) {
            memcpy(&db->buffers[c->dstArrayElement],
                   &sb->buffers[c->srcArrayElement],
                   count * sizeof(GnmBuffer));
        }
        if (db->textures && sb->textures) {
            memcpy(&db->textures[c->dstArrayElement],
                   &sb->textures[c->srcArrayElement],
                   count * sizeof(GnmTexture));
        }
        if (db->samplers && sb->samplers) {
            memcpy(&db->samplers[c->dstArrayElement],
                   &sb->samplers[c->srcArrayElement],
                   count * sizeof(GnmSampler));
        }
    }
}


/* psbc (RADV-based) shaders read descriptor set 0 through one pointer
 * (PTR_INDIRECTRESOURCETABLE): binding i lives at i * 64 bytes, with
 * buffers as 16-byte V#, images as 32-byte T#, samplers as 16-byte S#, and a
 * combined image+sampler as T# then S# (48 bytes); array elements follow
 * each other.  Build that table inside the command buffer and point the
 * stage's user-data register at it. */
#define VK_PS4_PSBC_BINDING_STRIDE 64u

static uint32_t psbc_desc_bytes(VkDescriptorType t) {
    switch (t) {
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:          return 32;
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: return 48;
    default:                                        return 16;
    }
}

static void bind_psbc_table(VkPs4CommandBuffer *cmd, GnmShaderStage stage, uint32_t reg,
                            VkPs4DescriptorSet *set, uint32_t dynamicOffsetCount,
                            const uint32_t *pDynamicOffsets) {
    if (!set) return;
    uint32_t size = 0;
    for (uint32_t bi = 0; bi < set->binding_count; bi++) {
        const VkPs4DescriptorBinding *b = &set->bindings[bi];
        if (!b->count) continue;
        uint32_t end = b->binding_number * VK_PS4_PSBC_BINDING_STRIDE +
                       psbc_desc_bytes(b->type) * b->count;
        if (end > size) size = end;
    }
    if (!size) return;
    uint8_t *table = (uint8_t *)sceGnmCmdAllocInside(&cmd->gnm_cmd, size, 256);
    if (!table) {
        vk_ps4_log("bind_psbc_table: no room for %u bytes", size);
        return;
    }
    memset(table, 0, size);
    uint32_t dyn = 0;
    for (uint32_t bi = 0; bi < set->binding_count; bi++) {
        const VkPs4DescriptorBinding *b = &set->bindings[bi];
        if (!b->count) continue;
        const uint32_t esz = psbc_desc_bytes(b->type);
        const bool is_dynamic = b->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                                b->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
        for (uint32_t e = 0; e < b->count; e++) {
            uint8_t *dst = table + b->binding_number * VK_PS4_PSBC_BINDING_STRIDE + e * esz;
            switch (b->type) {
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
                if (b->textures) memcpy(dst, &b->textures[e], 32);
                break;
            case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
                if (b->textures) memcpy(dst, &b->textures[e], 32);
                if (b->samplers) memcpy(dst + 32, &b->samplers[e], 16);
                break;
            case VK_DESCRIPTOR_TYPE_SAMPLER:
                if (b->samplers) memcpy(dst, &b->samplers[e], 16);
                break;
            default:
                if (b->buffers) {
                    GnmBuffer v = b->buffers[e];
                    if (is_dynamic && dyn < dynamicOffsetCount && pDynamicOffsets) {
                        uint64_t a = ((uint64_t)v.baseaddresshi << 32) | v.baseaddress;
                        a += pDynamicOffsets[dyn];
                        v.baseaddress = (uint32_t)a;
                        v.baseaddresshi = (uint32_t)(a >> 32) & 0xfff;
                    }
                    memcpy(dst, &v, 16);
                    {   /* DEBUG: what uniform data does this draw read? (frames 300/301) */
                        extern unsigned vk_ps4_dbg_frame;
                        static unsigned dbg_n;
                        if ((vk_ps4_dbg_frame == 199 || vk_ps4_dbg_frame == 200) && dbg_n < 120) {
                            dbg_n++;
                            uint64_t a = ((uint64_t)v.baseaddresshi << 32) | v.baseaddress;
                            const float *f = (const float *)(uintptr_t)a;
                            vk_ps4_log("DBGU f%u stage=%d bind=%u dyn=%d/%u off=%u va=0x%llx n=%u | %g %g %g %g | %g %g %g %g | %g %g %g %g | %g %g %g %g",
                                       vk_ps4_dbg_frame, (int)stage, b->binding_number, (int)is_dynamic, dynamicOffsetCount,
                                       (is_dynamic && dyn < dynamicOffsetCount && pDynamicOffsets) ? pDynamicOffsets[dyn] : 0u,
                                       (unsigned long long)a, v.numrecords,
                                       f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7],
                                       f[8], f[9], f[10], f[11], f[12], f[13], f[14], f[15]);
                        }
                    }
                }
                break;
            }
            if (is_dynamic) dyn++;
        }
    }
    /* psbc table pointers are one SGPR (the high half is compiled in as
     * address32_hi); a 64-bit write would clobber the next user SGPR. */
    sceGnmDrawCmdSetUserData(&cmd->gnm_cmd, stage, reg, (uint32_t)(uintptr_t)table);
    VK_PS4_TRACE_N(20, "bind_psbc_table: stage=%d reg=%u size=%u at %p", (int)stage, reg, size, (void *)table);
}

/* === vkCmdBindDescriptorSets === */
VKAPI_ATTR void VKAPI_CALL
vk_ps4_CmdBindDescriptorSets(VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint,
                              VkPipelineLayout layout, uint32_t firstSet, uint32_t setCount,
                              const VkDescriptorSet *pDescriptorSets, uint32_t dynamicOffsetCount,
                              const uint32_t *pDynamicOffsets) {
    VK_PS4_PROF(BINDDESC);
    if (!commandBuffer || !pDescriptorSets) return;
    VkPs4CommandBuffer *cmd = (VkPs4CommandBuffer *)commandBuffer;
    VkPs4PipelineLayout *pl = (VkPs4PipelineLayout *)layout;
    if (!pl) return;

    GnmShaderStage stage = vk_bind_point_to_gnm_stage(pipelineBindPoint);

    /* Get the current pipeline to access input usage slot tables */
    VkPs4Pipeline *pipe = cmd->current_pipeline;
    VK_PS4_TRACE_N(30, "BindDescriptorSets: bp=%d first=%u count=%u dyn=%u pipe=%p vs_slots=%u ps_slots=%u",
                   (int)pipelineBindPoint, firstSet, setCount, dynamicOffsetCount, (void *)pipe,
                   pipe ? pipe->vs_input_usage_slot_count : 0u, pipe ? pipe->ps_input_usage_slot_count : 0u);
    if (!pipe) return;

    /* Get the appropriate input usage slot table */
    const GnmInputUsageSlot *slots = NULL;
    uint32_t slot_count = 0;

    /* Pre-compute dynamic offsets per (set_idx, binding_number, array_element).
     * Vulkan spec: offsets are consumed set-major, binding-number-ascending,
     * with one offset per dynamic descriptor (not per binding).
     * For a binding with descriptorCount=N of DYNAMIC type, N offsets are consumed.
     * We build a lookup table before the stage loop to avoid double-consuming
     * offsets for bindings shared between VS and PS. */
    uint32_t dyn_map_cap = dynamicOffsetCount;
    if (dyn_map_cap > 256) dyn_map_cap = 256;
    struct dyn_offset_map {
        uint32_t set_idx;
        uint32_t binding;
        uint32_t array_elem;
        uint32_t offset;
    };
    struct dyn_offset_map dyn_map[256];
    uint32_t dyn_map_count = 0;
    uint32_t dyn_off_consumed = 0;

    for (uint32_t si = 0; si < setCount && dyn_off_consumed < dynamicOffsetCount; si++) {
        VkPs4DescriptorSet *set = (VkPs4DescriptorSet *)pDescriptorSets[si];
        if (!set) continue;
        /* Bindings are stored in layout order (ascending binding number). */
        for (uint32_t bi = 0; bi < set->binding_count; bi++) {
            VkPs4DescriptorBinding *b = &set->bindings[bi];
            if (b->count == 0) continue;
            bool is_dynamic = (b->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                               b->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
            if (!is_dynamic) continue;
            /* Consume one offset per array element */
            for (uint32_t e = 0; e < b->count && dyn_off_consumed < dynamicOffsetCount; e++) {
                if (dyn_map_count < dyn_map_cap) {
                    dyn_map[dyn_map_count].set_idx = firstSet + si;
                    dyn_map[dyn_map_count].binding = b->binding_number;
                    dyn_map[dyn_map_count].array_elem = e;
                    dyn_map[dyn_map_count].offset = pDynamicOffsets[dyn_off_consumed];
                    dyn_map_count++;
                }
                dyn_off_consumed++;
            }
        }
    }

    /* Helper to look up a dynamic offset for a given (set_idx, binding) */
    /* (defined as a lambda-like macro for brevity) */

    if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS) {
        /* Emit for both VS and PS stages */
        for (int s = 0; s < 2; s++) {
            if (s == 0) {
                slots = pipe->vs_input_usage_slots;
                slot_count = pipe->vs_input_usage_slot_count;
                stage = GNM_STAGE_VS;
            } else {
                slots = pipe->ps_input_usage_slots;
                slot_count = pipe->ps_input_usage_slot_count;
                stage = GNM_STAGE_PS;
            }

            for (uint32_t i = 0; i < slot_count; i++) {
                const GnmInputUsageSlot *slot = &slots[i];
                if (slot->usagetype == GNM_SHINPUTUSAGE_PTR_INDIRECTRESOURCETABLE) {
                    if (firstSet == 0 && setCount > 0)
                        bind_psbc_table(cmd, stage, slot->startregister,
                                        (VkPs4DescriptorSet *)pDescriptorSets[0],
                                        dynamicOffsetCount, pDynamicOffsets);
                    continue;
                }
                uint32_t apislot = slot->apislot;

                /* Find the binding across all bound sets.
                 * Track which set it was found in for dynamic offset lookup.
                 * The actual Vulkan set index is firstSet + si. */
                VkPs4DescriptorBinding *b = NULL;
                uint32_t found_set_idx = 0;
                for (uint32_t si = 0; si < setCount; si++) {
                    VkPs4DescriptorSet *set = (VkPs4DescriptorSet *)pDescriptorSets[si];
                    if (set) {
                        b = find_binding(set, apislot);
                        if (b) {
                            found_set_idx = firstSet + si;
                            break;
                        }
                    }
                }
                if (!b || b->count == 0) continue;

                /* Check if this is a dynamic binding */
                bool is_dynamic = (b->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                                   b->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);

                /* Emit the appropriate Set*UserData command based on usage type.
                 * For IMM_* types with array bindings (count > 1), emit each
                 * element at consecutive user-data registers.
                 * Vsharp = 4 regs, Tsharp = 8 regs, Ssharp = 4 regs. */
                switch (slot->usagetype) {
                case GNM_SHINPUTUSAGE_IMM_CONSTBUFFER:
                case GNM_SHINPUTUSAGE_IMM_VERTEXBUFFER:
                    /* Buffer resource → Vsharp (4 regs each) */
                    if (b->buffers) {
                        for (uint32_t e = 0; e < b->count; e++) {
                            /* Look up per-element dynamic offset */
                            uint32_t dyn_offset = 0;
                            bool has_dyn_offset = false;
                            if (is_dynamic) {
                                for (uint32_t dm = 0; dm < dyn_map_count; dm++) {
                                    if (dyn_map[dm].set_idx == found_set_idx &&
                                        dyn_map[dm].binding == apislot &&
                                        dyn_map[dm].array_elem == e) {
                                        dyn_offset = dyn_map[dm].offset;
                                        has_dyn_offset = true;
                                        break;
                                    }
                                }
                            }
                            if (is_dynamic && has_dyn_offset) {
                                /* Rebuild buffer descriptor with dynamic offset */
                                GnmBuffer adjusted = b->buffers[e];
                                char *base = (char *)sceGnmBufGetBaseAddress(&adjusted);
                                sceGnmBufSetBaseAddress(&adjusted, base + dyn_offset);
                                sceGnmDrawCmdSetVsharpUserData(
                                    &cmd->gnm_cmd, stage,
                                    slot->startregister + e * 4,
                                    &adjusted
                                );
                            } else {
                                sceGnmDrawCmdSetVsharpUserData(
                                    &cmd->gnm_cmd, stage,
                                    slot->startregister + e * 4,
                                    &b->buffers[e]
                                );
                            }
                        }
                    }
                    break;
                case GNM_SHINPUTUSAGE_IMM_RESOURCE:
                case GNM_SHINPUTUSAGE_IMM_RWRESOURCE:
                    /* Texture resource → Tsharp (8 regs each) */
                    if (b->textures) {
                        for (uint32_t e = 0; e < b->count; e++) {
                            sceGnmDrawCmdSetTsharpUserData(
                                &cmd->gnm_cmd, stage,
                                slot->startregister + e * 8,
                                &b->textures[e]
                            );
                        }
                    }
                    break;
                case GNM_SHINPUTUSAGE_IMM_SAMPLER:
                    /* Sampler resource → Ssharp (4 regs each) */
                    if (b->samplers) {
                        for (uint32_t e = 0; e < b->count; e++) {
                            sceGnmDrawCmdSetSsharpUserData(
                                &cmd->gnm_cmd, stage,
                                slot->startregister + e * 4,
                                &b->samplers[e]
                            );
                        }
                    }
                    break;
                case GNM_SHINPUTUSAGE_PTR_CONSTBUFFERTABLE:
                case GNM_SHINPUTUSAGE_PTR_RESOURCETABLE:
                case GNM_SHINPUTUSAGE_PTR_SAMPLERTABLE:
                case GNM_SHINPUTUSAGE_PTR_RWRESOURCETABLE:
                case GNM_SHINPUTUSAGE_PTR_VERTEXBUFFERTABLE:
                    /* Pointer-based resource table — set a pointer to
                     * the descriptor array in GPU memory.
                     * For MVP, we set the pointer to the first resource
                     * in the binding's array. */
                    if (b->buffers) {
                        sceGnmDrawCmdSetPointerUserData(
                            &cmd->gnm_cmd, stage, slot->startregister,
                            b->buffers
                        );
                    } else if (b->textures) {
                        sceGnmDrawCmdSetPointerUserData(
                            &cmd->gnm_cmd, stage, slot->startregister,
                            b->textures
                        );
                    } else if (b->samplers) {
                        sceGnmDrawCmdSetPointerUserData(
                            &cmd->gnm_cmd, stage, slot->startregister,
                            b->samplers
                        );
                    }
                    break;
                default:
                    /* Other usage types not handled in MVP */
                    break;
                }
            }
        }
    } else if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE) {
        /* Compute pipeline — CS input usage slots stored in
         * pipe->vs_input_usage_slots (reused for CS). */
        slots = pipe->vs_input_usage_slots;
        slot_count = pipe->vs_input_usage_slot_count;
        stage = GNM_STAGE_CS;

        for (uint32_t i = 0; i < slot_count; i++) {
            const GnmInputUsageSlot *slot = &slots[i];
                if (slot->usagetype == GNM_SHINPUTUSAGE_PTR_INDIRECTRESOURCETABLE) {
                    if (firstSet == 0 && setCount > 0)
                        bind_psbc_table(cmd, stage, slot->startregister,
                                        (VkPs4DescriptorSet *)pDescriptorSets[0],
                                        dynamicOffsetCount, pDynamicOffsets);
                    continue;
                }
            uint32_t apislot = slot->apislot;

            VkPs4DescriptorBinding *b = NULL;
            uint32_t found_set_idx = 0;
            for (uint32_t si = 0; si < setCount; si++) {
                VkPs4DescriptorSet *set = (VkPs4DescriptorSet *)pDescriptorSets[si];
                if (set) {
                    b = find_binding(set, apislot);
                    if (b) {
                        found_set_idx = firstSet + si;
                        break;
                    }
                }
            }
            if (!b || b->count == 0) continue;

            /* Check if this is a dynamic binding */
            bool is_dynamic = (b->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                               b->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);

            switch (slot->usagetype) {
            case GNM_SHINPUTUSAGE_IMM_CONSTBUFFER:
            case GNM_SHINPUTUSAGE_IMM_VERTEXBUFFER:
                if (b->buffers) {
                    for (uint32_t e = 0; e < b->count; e++) {
                        /* Look up per-element dynamic offset */
                        uint32_t dyn_offset = 0;
                        bool has_dyn_offset = false;
                        if (is_dynamic) {
                            for (uint32_t dm = 0; dm < dyn_map_count; dm++) {
                                if (dyn_map[dm].set_idx == found_set_idx &&
                                    dyn_map[dm].binding == apislot &&
                                    dyn_map[dm].array_elem == e) {
                                    dyn_offset = dyn_map[dm].offset;
                                    has_dyn_offset = true;
                                    break;
                                }
                            }
                        }
                        if (is_dynamic && has_dyn_offset) {
                            GnmBuffer adjusted = b->buffers[e];
                            char *base = (char *)sceGnmBufGetBaseAddress(&adjusted);
                            sceGnmBufSetBaseAddress(&adjusted, base + dyn_offset);
                            sceGnmDrawCmdSetVsharpUserData(
                                &cmd->gnm_cmd, stage,
                                slot->startregister + e * 4,
                                &adjusted
                            );
                        } else {
                            sceGnmDrawCmdSetVsharpUserData(
                                &cmd->gnm_cmd, stage,
                                slot->startregister + e * 4,
                                &b->buffers[e]
                            );
                        }
                    }
                }
                break;
            case GNM_SHINPUTUSAGE_IMM_RESOURCE:
            case GNM_SHINPUTUSAGE_IMM_RWRESOURCE:
                if (b->textures) {
                    for (uint32_t e = 0; e < b->count; e++) {
                        sceGnmDrawCmdSetTsharpUserData(
                            &cmd->gnm_cmd, stage,
                            slot->startregister + e * 8,
                            &b->textures[e]
                        );
                    }
                }
                break;
            case GNM_SHINPUTUSAGE_IMM_SAMPLER:
                if (b->samplers) {
                    for (uint32_t e = 0; e < b->count; e++) {
                        sceGnmDrawCmdSetSsharpUserData(
                            &cmd->gnm_cmd, stage,
                            slot->startregister + e * 4,
                            &b->samplers[e]
                        );
                    }
                }
                break;
            case GNM_SHINPUTUSAGE_PTR_CONSTBUFFERTABLE:
            case GNM_SHINPUTUSAGE_PTR_RESOURCETABLE:
            case GNM_SHINPUTUSAGE_PTR_SAMPLERTABLE:
            case GNM_SHINPUTUSAGE_PTR_RWRESOURCETABLE:
                if (b->buffers) {
                    sceGnmDrawCmdSetPointerUserData(
                        &cmd->gnm_cmd, stage, slot->startregister,
                        b->buffers
                    );
                } else if (b->textures) {
                    sceGnmDrawCmdSetPointerUserData(
                        &cmd->gnm_cmd, stage, slot->startregister,
                        b->textures
                    );
                } else if (b->samplers) {
                    sceGnmDrawCmdSetPointerUserData(
                        &cmd->gnm_cmd, stage, slot->startregister,
                        b->samplers
                    );
                }
                break;
            default:
                break;
            }
        }
    }

    (void)pl;
}

/* === Sampler === */

VKAPI_ATTR VkResult VKAPI_CALL
vk_ps4_CreateSampler(VkDevice device, const VkSamplerCreateInfo *pCreateInfo,
                     const VkAllocationCallbacks *pAllocator, VkSampler *pSampler) {
    if (!device || !pCreateInfo || !pSampler) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkPs4Device *dev = (VkPs4Device *)device;
    const VkAllocationCallbacks *alloc = pAllocator ? pAllocator : &dev->allocator;

    GnmSampler *sampler = vk_ps4_alloc_zero(alloc, sizeof(*sampler), 16);
    if (!sampler) return VK_ERROR_OUT_OF_HOST_MEMORY;

    build_sampler_descriptor(sampler, pCreateInfo);

    *pSampler = (VkSampler)sampler;
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
vk_ps4_DestroySampler(VkDevice device, VkSampler sampler, const VkAllocationCallbacks *pAllocator) {
    if (!device || !sampler) return;
    VkPs4Device *dev = (VkPs4Device *)device;
    const VkAllocationCallbacks *alloc = pAllocator ? pAllocator : &dev->allocator;
    vk_ps4_free(alloc, (void *)sampler);
}
