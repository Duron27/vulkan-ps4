/*
 * vk_ps4_entry.c — ICD entry point and loader interface.
 *
 * On host (for testing), the Vulkan loader calls vk_icdNegotiateLoaderICDInterfaceVersion
 * and vk_icdGetInstanceProcAddr to discover our functions.
 *
 * On PS4 (no loader), applications link libvulkan_ps4 and call vk* symbols
 * directly. The dispatch table in vk_ps4_dispatch.c maps names to implementations.
 */

#include "vk_ps4.h"
#include "vk_ps4_internal.h"

#include <stdlib.h>
#include <string.h>

/* === Loader interface === */

VKAPI_ATTR VkResult VKAPI_CALL
vk_icdNegotiateLoaderICDInterfaceVersion(uint32_t *pVersion) {
    if (!pVersion) return VK_ERROR_INITIALIZATION_FAILED;
    /* We support ICD interface version 5 (Vulkan 1.0+ loader).
     * Version 5 is sufficient for Vulkan 1.1 — the loader interface
     * version is about the ICD-loader contract, not the API version. */
    if (*pVersion >= 5) {
        *pVersion = 5;
        return VK_SUCCESS;
    }
    return VK_ERROR_INCOMPATIBLE_DRIVER;
}

/* Instance extensions: VK_KHR_surface + Vulkan 1.1 promoted instance extensions */
static const VkExtensionProperties g_instance_extensions[] = {
    {VK_KHR_SURFACE_EXTENSION_NAME, 1},
    /* Vulkan 1.1 promoted extensions (advertised for backwards compat) */
    {VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME, 2},
    {VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME, 1},
    {VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME, 1},
    {VK_KHR_EXTERNAL_FENCE_CAPABILITIES_EXTENSION_NAME, 1},
    {VK_KHR_DEVICE_GROUP_CREATION_EXTENSION_NAME, 1},
};
static const uint32_t g_instance_ext_count =
    sizeof(g_instance_extensions) / sizeof(g_instance_extensions[0]);

/* Device extensions: VK_KHR_swapchain + Vulkan 1.1 promoted device extensions */
static const VkExtensionProperties g_device_extensions[] = {
    {VK_KHR_SWAPCHAIN_EXTENSION_NAME, 1},
    {VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME, 1},
    /* Vulkan 1.1 promoted extensions (advertised for backwards compat) */
    {VK_KHR_GET_MEMORY_REQUIREMENTS_2_EXTENSION_NAME, 1},
    {VK_KHR_BIND_MEMORY_2_EXTENSION_NAME, 1},
    {VK_KHR_MAINTENANCE1_EXTENSION_NAME, 2},
    {VK_KHR_MAINTENANCE2_EXTENSION_NAME, 1},
    {VK_KHR_MAINTENANCE3_EXTENSION_NAME, 1},
    {VK_KHR_DESCRIPTOR_UPDATE_TEMPLATE_EXTENSION_NAME, 1},
    {VK_KHR_DEDICATED_ALLOCATION_EXTENSION_NAME, 3},
    {VK_KHR_DEVICE_GROUP_EXTENSION_NAME, 4},
    {VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME, 1},
    {VK_KHR_EXTERNAL_FENCE_EXTENSION_NAME, 1},
    {VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME, 1},
    {VK_KHR_MULTIVIEW_EXTENSION_NAME, 1},
    {VK_KHR_VARIABLE_POINTERS_EXTENSION_NAME, 1},
    {VK_KHR_SAMPLER_YCBCR_CONVERSION_EXTENSION_NAME, 1},
    {VK_KHR_SHADER_DRAW_PARAMETERS_EXTENSION_NAME, 1},
    {VK_KHR_16BIT_STORAGE_EXTENSION_NAME, 1},
    /* Phase 4: Optional extensions */
    {VK_KHR_DRIVER_PROPERTIES_EXTENSION_NAME, 1},
    {VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME, 1},
    {VK_KHR_IMAGELESS_FRAMEBUFFER_EXTENSION_NAME, 1},
    {VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME, 2},
    {VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME, 2},
    {VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME, 1},
    {VK_KHR_DEPTH_STENCIL_RESOLVE_EXTENSION_NAME, 1},
    {VK_KHR_SPIRV_1_4_EXTENSION_NAME, 1},
    {VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME, 1},
    {VK_EXT_SCALAR_BLOCK_LAYOUT_EXTENSION_NAME, 1},
    {VK_KHR_UNIFORM_BUFFER_STANDARD_LAYOUT_EXTENSION_NAME, 1},
    {VK_EXT_HOST_QUERY_RESET_EXTENSION_NAME, 1},
    {VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME, 1},
    {VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME, 1},
    {VK_KHR_SHADER_SUBGROUP_EXTENDED_TYPES_EXTENSION_NAME, 1},
    {VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME, 3},
    {VK_EXT_SEPARATE_STENCIL_USAGE_EXTENSION_NAME, 1},
};
static const uint32_t g_device_ext_count =
    sizeof(g_device_extensions) / sizeof(g_device_extensions[0]);

VKAPI_ATTR VkResult VKAPI_CALL
vk_icdEnumerateInstanceExtensionProperties(
    const char *pLayerName, uint32_t *pPropertyCount, VkExtensionProperties *pProperties
) {
    /* When pLayerName is non-NULL, the spec requires returning only that
     * layer's extensions.  This ICD supports no layers, so return 0. */
    if (pLayerName) {
        *pPropertyCount = 0;
        return VK_SUCCESS;
    }

    if (!pProperties) {
        *pPropertyCount = g_instance_ext_count;
        return VK_SUCCESS;
    }
    uint32_t avail = *pPropertyCount;
    if (avail < g_instance_ext_count) {
        /* Write as many as fit; report the number actually written */
        memcpy(pProperties, g_instance_extensions,
               avail * sizeof(VkExtensionProperties));
        *pPropertyCount = avail;
        return VK_INCOMPLETE;
    }
    memcpy(pProperties, g_instance_extensions, sizeof(g_instance_extensions));
    *pPropertyCount = g_instance_ext_count;
    return VK_SUCCESS;
}

/* Device extension enumeration — used by vkEnumerateDeviceExtensionProperties */
VKAPI_ATTR VkResult VKAPI_CALL
vk_ps4_enumerate_device_extensions(
    const char *pLayerName, uint32_t *pPropertyCount, VkExtensionProperties *pProperties
) {
    if (pLayerName) {
        *pPropertyCount = 0;
        return VK_SUCCESS;
    }
    if (!pProperties) {
        *pPropertyCount = g_device_ext_count;
        return VK_SUCCESS;
    }
    uint32_t avail = *pPropertyCount;
    if (avail < g_device_ext_count) {
        memcpy(pProperties, g_device_extensions,
               avail * sizeof(VkExtensionProperties));
        *pPropertyCount = avail;
        return VK_INCOMPLETE;
    }
    memcpy(pProperties, g_device_extensions, sizeof(g_device_extensions));
    *pPropertyCount = g_device_ext_count;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
vk_icdEnumerateInstanceLayerProperties(
    uint32_t *pPropertyCount, VkLayerProperties *pProperties
) {
    (void)pProperties;
    /* No layers */
    *pPropertyCount = 0;
    return VK_SUCCESS;
}

/* === vkGetInstanceProcAddr / vkGetDeviceProcAddr === */
/* These are implemented in vk_ps4_dispatch.c, which has the full name → function map. */

/* === Allocator helpers === */

#if defined(__ORBIS__) || defined(__PS4__)
#include <pthread.h>
#define VK_PS4_ORBIS_ONION_POOL 1
#define VK_PS4_ONION_POOL_BYTES (64ULL * 1024ULL * 1024ULL)

typedef struct VkPs4OnionBlock {
    size_t size; /* total block bytes including header & padding */
    int used;
    struct VkPs4OnionBlock *prev;
    struct VkPs4OnionBlock *next;
    struct VkPs4OnionBlock *free_prev;
    struct VkPs4OnionBlock *free_next;
} VkPs4OnionBlock;

static pthread_mutex_t g_onion_mtx = PTHREAD_MUTEX_INITIALIZER;
static GnmDirectMemory g_onion_mem;
static uint8_t *g_onion_base = NULL;
static size_t g_onion_size = 0;
static VkPs4OnionBlock *g_onion_head = NULL;
static VkPs4OnionBlock *g_onion_free_head = NULL;

static void onion_free_push(VkPs4OnionBlock *b) {
    b->free_prev = NULL;
    b->free_next = g_onion_free_head;
    if (g_onion_free_head) g_onion_free_head->free_prev = b;
    g_onion_free_head = b;
}

static void onion_free_remove(VkPs4OnionBlock *b) {
    if (b->free_prev) b->free_prev->free_next = b->free_next;
    else if (g_onion_free_head == b) g_onion_free_head = b->free_next;
    if (b->free_next) b->free_next->free_prev = b->free_prev;
    b->free_prev = NULL;
    b->free_next = NULL;
}

static void vk_ps4_onion_init_locked(void) {
    if (g_onion_base) return;
    GnmError err = sceGnmDirectMemoryAllocate(
        &g_onion_mem, VK_PS4_ONION_POOL_BYTES, 64 * 1024,
        0 /* WB_ONION */, GNM_PROT_CPU_GPU_RW
    );
    if (err != GNM_ERROR_OK || !g_onion_mem.mapped) {
        vk_ps4_log("onion_pool: DirectMemoryAllocate FAILED: %d", (int)err);
        return;
    }
    g_onion_base = (uint8_t *)g_onion_mem.mapped;
    g_onion_size = (size_t)g_onion_mem.size;
    g_onion_head = (VkPs4OnionBlock *)g_onion_base;
    g_onion_head->size = g_onion_size;
    g_onion_head->used = 0;
    g_onion_head->prev = NULL;
    g_onion_head->next = NULL;
    g_onion_free_head = NULL;
    onion_free_push(g_onion_head);
    vk_ps4_log("onion_pool: allocated %llu bytes at %p",
               (unsigned long long)g_onion_size, (void *)g_onion_base);
}

/* High 32 bits of the onion pool.  Shaders take 32-bit pointers to tables
 * built in command buffers (onion memory), so the whole pool must sit
 * inside one 4 GB window. */
uint32_t vk_ps4_onion_address32_hi(void) {
    pthread_mutex_lock(&g_onion_mtx);
    vk_ps4_onion_init_locked();
    pthread_mutex_unlock(&g_onion_mtx);
    uint64_t lo = (uint64_t)(uintptr_t)g_onion_base;
    uint64_t hi = lo + g_onion_size - 1;
    if ((lo >> 32) != (hi >> 32))
        vk_ps4_log("onion_pool: %p..%p crosses a 4 GB boundary; 32-bit table pointers will break",
                   (void *)(uintptr_t)lo, (void *)(uintptr_t)hi);
    return (uint32_t)(lo >> 32);
}

static void *vk_ps4_onion_alloc(size_t size, size_t alignment) {
    if (size == 0) size = 1;
    if (alignment < 256) alignment = 256;
    if ((alignment & (alignment - 1)) != 0) {
        size_t a = 256;
        while (a < alignment) a <<= 1;
        alignment = a;
    }
    pthread_mutex_lock(&g_onion_mtx);
    vk_ps4_onion_init_locked();
    if (!g_onion_head) {
        pthread_mutex_unlock(&g_onion_mtx);
        return NULL;
    }
    for (VkPs4OnionBlock *b = g_onion_free_head; b; b = b->free_next) {
        uintptr_t blk_start = (uintptr_t)b;
        uintptr_t payload = (blk_start + sizeof(VkPs4OnionBlock) + sizeof(void *) + alignment - 1)
                            & ~(uintptr_t)(alignment - 1);
        size_t needed = (size_t)((payload - blk_start) + size);
        needed = (needed + 255u) & ~(size_t)255u;
        if (b->size < needed) continue;
        onion_free_remove(b);
        size_t rem = b->size - needed;
        if (rem >= 512) {
            VkPs4OnionBlock *nb = (VkPs4OnionBlock *)((uint8_t *)b + needed);
            nb->size = rem;
            nb->used = 0;
            nb->prev = b;
            nb->next = b->next;
            if (nb->next) nb->next->prev = nb;
            b->next = nb;
            b->size = needed;
            onion_free_push(nb);
        }
        b->used = 1;
        ((VkPs4OnionBlock **)payload)[-1] = b;
        pthread_mutex_unlock(&g_onion_mtx);
        return (void *)payload;
    }
    pthread_mutex_unlock(&g_onion_mtx);
    vk_ps4_log("onion_pool: OOM for size=%zu align=%zu", size, alignment);
    return NULL;
}

static int vk_ps4_onion_free(void *ptr) {
    uintptr_t p = (uintptr_t)ptr;
    uintptr_t base = (uintptr_t)g_onion_base;
    if (!base || p < base || p >= base + g_onion_size) return 0;
    pthread_mutex_lock(&g_onion_mtx);
    VkPs4OnionBlock *b = ((VkPs4OnionBlock **)ptr)[-1];
    b->used = 0;
    if (b->next && !b->next->used) {
        VkPs4OnionBlock *n = b->next;
        onion_free_remove(n);
        b->size += n->size;
        b->next = n->next;
        if (b->next) b->next->prev = b;
    }
    if (b->prev && !b->prev->used) {
        VkPs4OnionBlock *pr = b->prev;
        pr->size += b->size;
        pr->next = b->next;
        if (pr->next) pr->next->prev = pr;
    } else {
        onion_free_push(b);
    }
    pthread_mutex_unlock(&g_onion_mtx);
    return 1;
}
#endif

void *vk_ps4_alloc(const VkAllocationCallbacks *alloc, size_t size, size_t alignment) {
#if defined(__ORBIS__) || defined(__PS4__)
    (void)alloc;
    void *gpu_ptr = vk_ps4_onion_alloc(size, alignment);
    if (gpu_ptr) return gpu_ptr;
    if (alignment < sizeof(void *)) alignment = sizeof(void *);
    void *raw = malloc(size + alignment + sizeof(void *));
    if (!raw) return NULL;
    uintptr_t addr = ((uintptr_t)raw + sizeof(void *) + alignment - 1) & ~(uintptr_t)(alignment - 1);
    ((void **)addr)[-1] = raw;
    return (void *)addr;
#else
    if (alloc && alloc->pfnAllocation) {
        return alloc->pfnAllocation(alloc->pUserData, size, alignment, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
    }
#if defined(_MSC_VER)
    if (alignment <= sizeof(void *)) {
        return malloc(size);
    }
    return _aligned_malloc(size, alignment);
#else
    if (alignment <= sizeof(void *)) {
        return malloc(size);
    }
    void *ptr = NULL;
    if (posix_memalign(&ptr, alignment, size) != 0) {
        return NULL;
    }
    return ptr;
#endif
#endif
}

void *vk_ps4_alloc_zero(const VkAllocationCallbacks *alloc, size_t size, size_t alignment) {
    void *ptr = vk_ps4_alloc(alloc, size, alignment);
    if (ptr) {
        memset(ptr, 0, size);
    }
    return ptr;
}

void vk_ps4_free(const VkAllocationCallbacks *alloc, void *ptr) {
    if (!ptr) {
        return;
    }
#if defined(__ORBIS__) || defined(__PS4__)
    (void)alloc;
    if (vk_ps4_onion_free(ptr)) return;
    free(((void **)ptr)[-1]);
#else
    if (alloc && alloc->pfnFree) {
        alloc->pfnFree(alloc->pUserData, ptr);
        return;
    }
#if defined(_MSC_VER)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
#endif
}
