/*
 * vk_ps4_shader.c — VkShaderModule implementation via libpsbc.
 *
 * vkCreateShaderModule compiles SPIR-V → GCN binary using libpsbc,
 * then extracts shader metadata (stage registers, input usage slots)
 * from the GnmShaderFileHeader.
 */

#include "vk_ps4_internal.h"

#include <string.h>
#include <stdio.h>
#include <sys/stat.h>

#ifdef VK_PS4_HAVE_PSBC
#include "psbc_compile.h"
#endif

#ifdef VK_PS4_HAVE_SPIRV_TOOLS
#include <spirv-tools/libspirv.h>
#endif

VKAPI_ATTR VkResult VKAPI_CALL
vk_ps4_CreateShaderModule(VkDevice device, const VkShaderModuleCreateInfo *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator, VkShaderModule *pShaderModule) {
    VK_PS4_LOG_ENTRY();
    if (!device || !pCreateInfo || !pShaderModule) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    VkPs4Device *dev = (VkPs4Device *)device;
    const VkAllocationCallbacks *alloc = pAllocator ? pAllocator : &dev->allocator;

    /* Basic SPIR-V sanity checks:
     * - codeSize must be a multiple of 4 (SPIR-V is a stream of uint32_t)
     * - minimum size is the 5-word header (20 bytes)
     * - magic number must be 0x07230203 */
    size_t spirv_size = pCreateInfo->codeSize;
    if (spirv_size == 0 || !pCreateInfo->pCode) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (spirv_size < 20 || (spirv_size % 4) != 0) {
        return VK_ERROR_INVALID_SHADER_NV;
    }
    const uint32_t *spirv_words = (const uint32_t *)pCreateInfo->pCode;
    if (spirv_words[0] != 0x07230203) {
        /* Not a valid SPIR-V magic number */
        return VK_ERROR_INVALID_SHADER_NV;
    }

#ifdef VK_PS4_HAVE_SPIRV_TOOLS
    /* Validate SPIR-V using SPIRV-Tools before storing it.
     * This catches malformed shaders early — before pipeline creation
     * triggers the expensive psbc compile path.  We use Vulkan 1.1
     * target env since the ICD advertises Vulkan 1.1. */
    {
        spv_context ctx = spvContextCreate(SPV_ENV_VULKAN_1_1);
        if (ctx) {
            spv_diagnostic diag = NULL;
            spv_result_t result = spvValidateBinary(
                ctx,
                spirv_words,
                spirv_size / sizeof(uint32_t),
                &diag
            );
            if (result != SPV_SUCCESS) {
                if (diag) {
                    fprintf(stderr, "vk_ps4: SPIR-V validation failed: %s\n",
                            diag->error ? diag->error : "(no message)");
                    vk_ps4_log("CreateShaderModule: SPIR-V validation FAILED: %s",
                               diag->error ? diag->error : "(no message)");
                    spvDiagnosticDestroy(diag);
                } else {
                    fprintf(stderr, "vk_ps4: SPIR-V validation failed (code %d)\n", result);
                    vk_ps4_log("CreateShaderModule: SPIR-V validation FAILED (code %d)", result);
                }
                spvContextDestroy(ctx);
                return VK_ERROR_INVALID_SHADER_NV;
            }
            if (diag) spvDiagnosticDestroy(diag);
            spvContextDestroy(ctx);
        }
    }
#endif

    VkPs4ShaderModule *mod = vk_ps4_alloc_zero(alloc, sizeof(*mod), 16);
    if (!mod) return VK_ERROR_OUT_OF_HOST_MEMORY;
    mod->type = VK_PS4_OBJ_SHADER_MODULE;
    mod->device = dev;
    mod->binary = NULL;
    mod->binary_size = 0;
    mod->has_metadata = false;

#ifdef VK_PS4_HAVE_PSBC
    /* Compile SPIR-V → GCN binary using libpsbc.
     * We don't know the stage from the module alone — SPIR-V doesn't encode
     * the stage in the module create info. The stage is determined when
     * creating the pipeline. So we store the SPIR-V and compile at pipeline
     * creation time.
     *
     * However, for the MVP we can try to detect the stage from SPIR-V
     * capabilities. For now, just store the SPIR-V and defer compilation. */

    /* Store a copy of the SPIR-V for later compilation.
     * spirv_size and pCode were already validated above. */
    void *spirv_copy = vk_ps4_alloc(alloc, spirv_size, 4);
    if (!spirv_copy) {
        vk_ps4_free(alloc, mod);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    memcpy(spirv_copy, pCreateInfo->pCode, spirv_size);

    /* Store SPIR-V as the "binary" for now — pipeline creation will compile it */
    mod->binary = spirv_copy;
    mod->binary_size = spirv_size;
#else
    /* No libpsbc — store SPIR-V as-is (stub mode).
     * spirv_size and pCode were already validated above. */
    void *spirv_copy = vk_ps4_alloc(alloc, spirv_size, 4);
    if (!spirv_copy) {
        vk_ps4_free(alloc, mod);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    memcpy(spirv_copy, pCreateInfo->pCode, spirv_size);
    mod->binary = spirv_copy;
    mod->binary_size = spirv_size;
#endif

    *pShaderModule = (VkShaderModule)mod;
    vk_ps4_log("CreateShaderModule: OK (size=%zu)", spirv_size);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
vk_ps4_DestroyShaderModule(VkDevice device, VkShaderModule shaderModule, const VkAllocationCallbacks *pAllocator) {
    if (!device || !shaderModule) return;
    VkPs4Device *dev = (VkPs4Device *)device;
    VkPs4ShaderModule *mod = (VkPs4ShaderModule *)shaderModule;
    const VkAllocationCallbacks *alloc = pAllocator ? pAllocator : &dev->allocator;
    if (mod->binary) {
        vk_ps4_free(alloc, mod->binary);
    }
    vk_ps4_free(alloc, mod);
}

/* Helper: compile a shader module for a specific stage using libpsbc.
 * Called from pipeline creation. Returns the compiled binary and metadata. */
/* SPI_SHADER_PGM_LO_* hold the code address >> 8, so shader code must start
 * on a 256-byte boundary.  psbc binaries put the code after the file header
 * (e.g. at +0x60), so the code inside an aligned allocation is NOT aligned and
 * the GPU would start executing inside the header.  Copy the code, plus the
 * constant data after it that the code reaches through s_getpc, into its own
 * aligned GPU allocation and point the metadata at it.
 * TODO: the copy lives as long as the process (not freed with the pipeline). */
void vk_ps4_place_shader_code(GnmShaderMetadata *md, const void *binary, size_t size) {
    if (!md || !md->shadercode || !binary) return;
    uintptr_t code = (uintptr_t)md->shadercode;
    if ((code & 0xff) == 0) return;
    if (code < (uintptr_t)binary || code >= (uintptr_t)binary + size) return;
    size_t n = (uintptr_t)binary + size - code;
    void *gpu = vk_ps4_alloc(NULL, n, 256);
    if (!gpu) return;
    memcpy(gpu, (const void *)code, n);
    md->shadercode = gpu;
}

/* Hash of a vertex input layout, mixed into the pipeline-cache key of vertex
 * shaders: psbc compiles the attribute fetches into the VS. */
uint64_t vk_ps4_vertex_input_hash(const VkPipelineVertexInputStateCreateInfo *vi) {
    uint64_t h = 0xcbf29ce484222325ull;
    if (!vi) return 0;
#define VKPS4_MIX(v) (h = (h ^ (uint64_t)(v)) * 0x100000001b3ull)
    for (uint32_t i = 0; i < vi->vertexAttributeDescriptionCount; i++) {
        const VkVertexInputAttributeDescription *a = &vi->pVertexAttributeDescriptions[i];
        VKPS4_MIX(a->location); VKPS4_MIX(a->binding); VKPS4_MIX(a->format); VKPS4_MIX(a->offset);
    }
    for (uint32_t i = 0; i < vi->vertexBindingDescriptionCount; i++) {
        const VkVertexInputBindingDescription *b = &vi->pVertexBindingDescriptions[i];
        VKPS4_MIX(b->binding); VKPS4_MIX(b->stride); VKPS4_MIX(b->inputRate);
    }
#undef VKPS4_MIX
    return h;
}

#ifdef VK_PS4_HAVE_PSBC
/* ---- On-disk shader cache --------------------------------------------
 * psbc compiles are what make the first seconds of an app slow, and the
 * in-memory VkPipelineCache dies with the process.  Each compiled binary is
 * also kept in a file named after a hash of everything that goes into the
 * compile: the SPIR-V, the stage, the vertex input layout (fetches are
 * compiled into the VS), the high half of the descriptor-table address, and
 * a stamp of the psbc library and this file.  Change any of those and the
 * key changes, so the shader compiles again; otherwise the binary is read
 * back.  A second, differently-seeded hash and the SPIR-V size are stored in
 * the file and checked on load, so a key collision can't feed in the wrong
 * binary.  Delete the directory to force everything to recompile. */
#ifndef VK_PS4_SHADER_CACHE_DIR
#ifdef __ORBIS__
#define VK_PS4_SHADER_CACHE_DIR "/data/vkps4_shadercache"
#endif
#endif
#ifndef VK_PS4_PSBC_STAMP
#define VK_PS4_PSBC_STAMP 0
#endif
#define VK_PS4_SHADER_CACHE_MAGIC 0x43535056u   /* "VPSC" */
#define VK_PS4_SHADER_CACHE_FORMAT 1u

typedef struct {
    uint32_t magic, format;
    uint64_t check;          /* second hash of the same inputs */
    uint32_t spirv_size, binary_size;
} VkPs4ShaderCacheHeader;

typedef struct { uint64_t a, b; } VkPs4ShaderKey;

static void key_mix(VkPs4ShaderKey *k, const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < n; i++) {
        k->a = (k->a ^ p[i]) * 0x100000001b3ull;
        k->b = (k->b ^ p[i]) * 0x00000100000001b3ull + 0x9e3779b97f4a7c15ull;
        k->b ^= k->b >> 29;
    }
}

static VkPs4ShaderKey shader_cache_key(const VkPs4ShaderModule *mod, const PsbcCompileOptions *opts) {
    VkPs4ShaderKey k = { 0xcbf29ce484222325ull, 0x84222325cbf29ce4ull };
    const uint64_t stamp = (uint64_t)VK_PS4_PSBC_STAMP;
    const uint32_t fmt = VK_PS4_SHADER_CACHE_FORMAT;
    key_mix(&k, &fmt, sizeof(fmt));
    key_mix(&k, &stamp, sizeof(stamp));
    key_mix(&k, __DATE__ __TIME__, sizeof(__DATE__ __TIME__));
    key_mix(&k, &opts->target, sizeof(opts->target));
    key_mix(&k, &opts->stage, sizeof(opts->stage));
    key_mix(&k, &opts->optimise, sizeof(opts->optimise));
    key_mix(&k, &opts->address32_hi, sizeof(opts->address32_hi));
    key_mix(&k, opts->entrypoint, strlen(opts->entrypoint));
    key_mix(&k, &opts->num_vertex_attribs, sizeof(opts->num_vertex_attribs));
    if (opts->num_vertex_attribs)
        key_mix(&k, opts->vertex_attribs, opts->num_vertex_attribs * sizeof(PsbcVertexAttrib));
    key_mix(&k, mod->binary, mod->binary_size);
    return k;
}

#ifdef VK_PS4_SHADER_CACHE_DIR
static void shader_cache_path(char *out, size_t n, VkPs4ShaderKey k) {
    snprintf(out, n, VK_PS4_SHADER_CACHE_DIR "/%016llx.bin", (unsigned long long)k.a);
}

/* Returns a vk_ps4_alloc'd binary, or NULL on a miss. */
static void *shader_cache_load(VkPs4ShaderKey k, size_t spirv_size,
                               const VkAllocationCallbacks *alloc, size_t *out_size) {
    char path[160];
    shader_cache_path(path, sizeof(path), k);
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    VkPs4ShaderCacheHeader h;
    void *bin = NULL;
    if (fread(&h, sizeof(h), 1, f) == 1 && h.magic == VK_PS4_SHADER_CACHE_MAGIC &&
        h.format == VK_PS4_SHADER_CACHE_FORMAT && h.check == k.b &&
        h.spirv_size == (uint32_t)spirv_size && h.binary_size > 0 &&
        h.binary_size < (16u << 20)) {
        bin = vk_ps4_alloc(alloc, h.binary_size, 16);
        if (bin && fread(bin, 1, h.binary_size, f) != h.binary_size) {
            vk_ps4_free(alloc, bin);
            bin = NULL;
        }
        if (bin) *out_size = h.binary_size;
    }
    fclose(f);
    return bin;
}

static void shader_cache_store(VkPs4ShaderKey k, size_t spirv_size,
                               const void *bin, size_t size) {
    static int dir_ready;
    if (!dir_ready) { mkdir(VK_PS4_SHADER_CACHE_DIR, 0777); dir_ready = 1; }
    char path[160], tmp[176];
    shader_cache_path(path, sizeof(path), k);
    /* Write a temp file and rename it, so a crash never leaves a torn entry. */
    snprintf(tmp, sizeof(tmp), "%s.%lx.tmp", path, (unsigned long)(uintptr_t)&k);
    FILE *f = fopen(tmp, "wb");
    if (!f) return;
    VkPs4ShaderCacheHeader h = { VK_PS4_SHADER_CACHE_MAGIC, VK_PS4_SHADER_CACHE_FORMAT,
                                 k.b, (uint32_t)spirv_size, (uint32_t)size };
    bool ok = fwrite(&h, sizeof(h), 1, f) == 1 && fwrite(bin, 1, size, f) == size;
    ok = (fclose(f) == 0) && ok;
    if (!ok || rename(tmp, path) != 0) remove(tmp);
}
#endif
#endif /* VK_PS4_HAVE_PSBC */

VkResult vk_ps4_compile_shader_module(VkPs4ShaderModule *mod, VkShaderStageFlagBits stage,
                                      const VkAllocationCallbacks *alloc,
                                      void **out_binary, size_t *out_binary_size,
                                      GnmShaderMetadata *out_metadata,
                                      const VkPipelineVertexInputStateCreateInfo *vi) {
    if (!mod || !mod->binary || mod->binary_size == 0) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

#ifdef VK_PS4_HAVE_PSBC
    /* libpsbc is initialized at device creation time (vk_ps4_CreateDevice).
     * No per-compile init/shutdown needed — psbc_compile_shader is safe to
     * call concurrently thanks to the refcounted init. */

    /* Set up compile options (zero-init to avoid stack garbage) */
    PsbcCompileOptions opts = {0};
    opts.target = PSBC_TARGET_PS4_BASE;
    opts.entrypoint = "main";
    opts.optimise = true;
    /* Descriptor and vertex buffer tables are built in command buffers,
     * which come from the onion pool; the shader gets their low 32 bits. */
    opts.address32_hi = vk_ps4_onion_address32_hi();

    /* Vertex shaders fetch their own inputs: give psbc the layout. */
    PsbcVertexAttrib vattribs[32];
    if (stage == VK_SHADER_STAGE_VERTEX_BIT && vi) {
        uint32_t n = 0;
        for (uint32_t i = 0; i < vi->vertexAttributeDescriptionCount && n < 32; i++) {
            const VkVertexInputAttributeDescription *a = &vi->pVertexAttributeDescriptions[i];
            uint32_t stride = 0, per_instance = 0;
            for (uint32_t b = 0; b < vi->vertexBindingDescriptionCount; b++) {
                if (vi->pVertexBindingDescriptions[b].binding == a->binding) {
                    stride = vi->pVertexBindingDescriptions[b].stride;
                    per_instance = vi->pVertexBindingDescriptions[b].inputRate == VK_VERTEX_INPUT_RATE_INSTANCE;
                }
            }
            vattribs[n++] = (PsbcVertexAttrib){ a->location, a->binding, (uint32_t)a->format,
                                                 a->offset, stride, per_instance };
        }
        opts.num_vertex_attribs = n;
        opts.vertex_attribs = vattribs;
    }

    /* Determine stage */
    const char *stage_name = "unknown";
    switch (stage) {
    case VK_SHADER_STAGE_VERTEX_BIT: opts.stage = PSBC_STAGE_VERTEX; stage_name = "VS"; break;
    case VK_SHADER_STAGE_FRAGMENT_BIT: opts.stage = PSBC_STAGE_FRAGMENT; stage_name = "PS"; break;
    case VK_SHADER_STAGE_COMPUTE_BIT: opts.stage = PSBC_STAGE_COMPUTE; stage_name = "CS"; break;
    case VK_SHADER_STAGE_GEOMETRY_BIT: opts.stage = PSBC_STAGE_GEOMETRY; stage_name = "GS"; break;
    case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT: opts.stage = PSBC_STAGE_TESS_CTRL; stage_name = "TCS"; break;
    case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT: opts.stage = PSBC_STAGE_TESS_EVAL; stage_name = "TES"; break;
    default:
        vk_ps4_log("compile_shader: unsupported stage %u", (unsigned)stage);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    vk_ps4_log("compile_shader: %s spirv=%zu bytes", stage_name, mod->binary_size);

    void *binary_copy = NULL;
    size_t binary_size = 0;
#ifdef VK_PS4_SHADER_CACHE_DIR
    const VkPs4ShaderKey key = shader_cache_key(mod, &opts);
    binary_copy = shader_cache_load(key, mod->binary_size, alloc, &binary_size);
    if (binary_copy) {
        vk_ps4_log("compile_shader: %s disk cache hit %016llx (%zu bytes)", stage_name,
                   (unsigned long long)key.a, binary_size);
        goto have_binary;
    }
#endif

    /* Compile */
    PsbcShaderOutput output = {0};
    PsbcResult result = psbc_compile_shader(
        mod->binary,        /* SPIR-V data */
        mod->binary_size,   /* SPIR-V size */
        &opts,
        &output
    );

    if (result != PSBC_RESULT_OK) {
        vk_ps4_log("compile_shader: %s FAILED psbc_result=%d", stage_name, (int)result);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    vk_ps4_log("compile_shader: %s OK binary=%zu bytes", stage_name, output.size);

    /* Copy the compiled binary */
    binary_copy = vk_ps4_alloc(alloc, output.size, 16);
    if (!binary_copy) {
        psbc_free_output(&output);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    memcpy(binary_copy, output.data, output.size);
    binary_size = output.size;
    psbc_free_output(&output);
#ifdef VK_PS4_SHADER_CACHE_DIR
    shader_cache_store(key, mod->binary_size, binary_copy, binary_size);
#endif

#ifdef VK_PS4_SHADER_CACHE_DIR
have_binary:
#endif
    *out_binary = binary_copy;
    *out_binary_size = binary_size;

    /* Extract metadata from the compiled binary */
    if (out_metadata) {
        GnmError gnm_err = sceGnmShaderBinaryGetMetadata(
            binary_copy, binary_size, out_metadata
        );
        if (gnm_err != GNM_ERROR_OK) {
            /* Metadata extraction failed — zero out metadata to be safe */
            memset(out_metadata, 0, sizeof(*out_metadata));
        }
        else vk_ps4_place_shader_code(out_metadata, binary_copy, binary_size);
    }

    return VK_SUCCESS;
#else
    (void)stage;
    (void)out_metadata;
    (void)vi;
    /* No libpsbc — return the raw SPIR-V (stub mode, won't work on real GPU) */
    *out_binary = mod->binary;
    *out_binary_size = mod->binary_size;
    return VK_SUCCESS;
#endif
}
