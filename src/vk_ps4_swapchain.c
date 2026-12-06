#include <stdio.h>
/*
 * vk_ps4_swapchain.c — VkSwapchainKHR implementation via GnmVideoOut.
 *
 * vkCreateSwapchainKHR opens a GnmVideoOut, allocates display buffers,
 * and creates VkImage wrappers for each buffer.
 * vkAcquireNextImageKHR returns the next available buffer.
 * vkQueuePresentKHR submits the command buffer with a flip command.
 */

#include "vk_ps4_internal.h"

#include <string.h>

VKAPI_ATTR VkResult VKAPI_CALL
vk_ps4_CreateSwapchainKHR(VkDevice device, const VkSwapchainCreateInfoKHR *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator, VkSwapchainKHR *pSwapchain) {
    VK_PS4_LOG_ENTRY();
    if (!device || !pCreateInfo || !pSwapchain) {
        vk_ps4_log_raw("CreateSwapchainKHR: NULL args, FAIL");
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    VkPs4Device *dev = (VkPs4Device *)device;
    const VkAllocationCallbacks *alloc = pAllocator ? pAllocator : &dev->allocator;

    VkPs4Swapchain *sc = vk_ps4_alloc_zero(alloc, sizeof(*sc), 16);
    if (!sc) return VK_ERROR_OUT_OF_HOST_MEMORY;
    sc->type = VK_PS4_OBJ_SWAPCHAIN_KHR;
    sc->device = dev;
    sc->create_info = *pCreateInfo;  /* shallow copy — see below for pointer fixup */
    sc->current_image = 0;

    /* Validate minImageCount */
    if (pCreateInfo->minImageCount == 0) {
        vk_ps4_free(alloc, sc);
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    /* Null out dangling pointers in create_info — we don't use them after creation */
    sc->create_info.pNext = NULL;
    sc->create_info.pQueueFamilyIndices = NULL;
    sc->create_info.oldSwapchain = VK_NULL_HANDLE;

    /* Initialize VideoOut */
    GnmVideoOutCreateInfo vo_info;
    uint32_t width = pCreateInfo->imageExtent.width;
    uint32_t height = pCreateInfo->imageExtent.height;
    if (width == 0 || height == 0) {
        width = GNM_VIDEO_OUT_DEFAULT_WIDTH;
        height = GNM_VIDEO_OUT_DEFAULT_HEIGHT;
    }
    sceGnmVideoOutInitDefaultCreateInfo(&vo_info, width, height);
    /* Scan out in the swapchain's byte order.  The default (A8B8G8R8) reads
     * the buffer as R,G,B,A bytes; a B8G8R8A8 swapchain needs A8R8G8B8 or red
     * and blue come out swapped on the TV.  Both are 8-bit "sRGB" video-out
     * formats, i.e. the bytes are shown as they are (no conversion). */
    switch (pCreateInfo->imageFormat) {
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
        vo_info.pixel_format = (int32_t)GNM_VIDEO_OUT_PIXEL_FORMAT_A8R8G8B8_SRGB;
        break;
    default:
        vo_info.pixel_format = (int32_t)GNM_VIDEO_OUT_PIXEL_FORMAT_A8B8G8R8_SRGB;
        break;
    }
    vk_ps4_log("CreateSwapchainKHR: imageFormat=%d -> videoout pixel format 0x%08x",
               (int)pCreateInfo->imageFormat, (unsigned)vo_info.pixel_format);

    /* Set number of buffers from swapchain create info */
    vo_info.numbuffers = pCreateInfo->minImageCount;
    if (vo_info.numbuffers > GNM_VIDEO_OUT_MAX_BUFFERS) {
        vo_info.numbuffers = GNM_VIDEO_OUT_MAX_BUFFERS;
    }
    if (vo_info.numbuffers == 0) {
        vk_ps4_free(alloc, sc);
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    /* Open VideoOut */
    vk_ps4_log("CreateSwapchainKHR: VideoOutOpen %ux%u buffers=%u",
               width, height, vo_info.numbuffers);
    GnmError err = sceGnmVideoOutOpen(&sc->video_out, &vo_info);
#ifdef __ORBIS__
    {
        extern int32_t sceGnmPlatGetBufferLabelAddress(int32_t, uint64_t *);
        uint64_t la = 0;
        if (err == GNM_ERROR_OK) sceGnmPlatGetBufferLabelAddress(sc->video_out.handle, &la);
        g_vkps4_dbg_vo_labels = la;
        vk_ps4_dbg_dump_vo_labels("swapchain created");
    }
#endif
    if (err != GNM_ERROR_OK) {
        vk_ps4_log("CreateSwapchainKHR: VideoOutOpen FAILED: %d", (int)err);
        vk_ps4_free(alloc, sc);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    vk_ps4_log_raw("CreateSwapchainKHR: VideoOutOpen OK");

    /* Create VkImage wrappers for each VideoOut buffer */
    sc->image_count = vo_info.numbuffers;
    sc->images = vk_ps4_alloc_zero(alloc, sc->image_count * sizeof(VkPs4Image), 16);
    if (!sc->images) {
        sceGnmVideoOutClose(&sc->video_out);
        vk_ps4_free(alloc, sc);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }

    bool rt_ok = true;
    for (uint32_t i = 0; i < sc->image_count; i++) {
        VkPs4Image *img = &sc->images[i];
        img->type = VK_PS4_OBJ_IMAGE;
        img->device = dev;
        memset(&img->create_info, 0, sizeof(img->create_info));
        img->create_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        img->create_info.imageType = VK_IMAGE_TYPE_2D;
        img->create_info.format = pCreateInfo->imageFormat;
        img->create_info.extent.width = width;
        img->create_info.extent.height = height;
        img->create_info.extent.depth = 1;
        img->create_info.mipLevels = 1;
        img->create_info.arrayLayers = 1;
        img->create_info.samples = VK_SAMPLE_COUNT_1_BIT;
        img->create_info.tiling = VK_IMAGE_TILING_OPTIMAL;
        img->create_info.usage = pCreateInfo->imageUsage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        img->create_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        img->is_render_target = true;
        img->layout = VK_IMAGE_LAYOUT_UNDEFINED;
        img->memory = NULL;
        /* Mark as swapchain image for WaitUntilSafeForRendering. */
        img->is_swapchain_image = true;
        img->video_out_handle = sc->video_out.handle;
        img->swapchain_buffer_index = i;

        /* Set up render target descriptor pointing to the VideoOut buffer */
        void *buffer = sceGnmVideoOutGetBuffer(&sc->video_out, i);
        if (!buffer) {
            rt_ok = false;
            break;
        }
        GnmDataFormat gnm_fmt = vk_ps4_vk_format_to_gnm(pCreateInfo->imageFormat);
        uint64_t rt_size = 0;
        uint32_t rt_align = 0;
        GnmError rt_err = sceGnmRtCreateColorTarget(
            &img->gnm_rt, buffer, gnm_fmt,
            width, height, 1, 1, 1,
            GNM_TM_DISPLAY_LINEAR_GENERAL, GNM_GPU_BASE,
            &rt_size, &rt_align
        );
        if (rt_err != GNM_ERROR_OK) {
            rt_ok = false;
            break;
        }
    }

    if (!rt_ok) {
        vk_ps4_free(alloc, sc->images);
        sceGnmVideoOutClose(&sc->video_out);
        vk_ps4_free(alloc, sc);
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    *pSwapchain = (VkSwapchainKHR)sc;
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
vk_ps4_DestroySwapchainKHR(VkDevice device, VkSwapchainKHR swapchain, const VkAllocationCallbacks *pAllocator) {
    if (!device || !swapchain) return;
    VkPs4Device *dev = (VkPs4Device *)device;
    VkPs4Swapchain *sc = (VkPs4Swapchain *)swapchain;
    const VkAllocationCallbacks *alloc = pAllocator ? pAllocator : &dev->allocator;

    /* Wait for GPU to finish any in-flight work on swapchain images
     * before freeing them.  The Vulkan spec says the app must not
     * destroy a swapchain while images are in use, but be defensive
     * to avoid GPU faults or memory corruption. */
    vk_ps4_DeviceWaitIdle(device);

    if (sc->images) {
        vk_ps4_free(alloc, sc->images);
    }
    sceGnmVideoOutClose(&sc->video_out);
    vk_ps4_free(alloc, sc);
}

VKAPI_ATTR VkResult VKAPI_CALL
vk_ps4_GetSwapchainImagesKHR(VkDevice device, VkSwapchainKHR swapchain,
                             uint32_t *pSwapchainImageCount, VkImage *pSwapchainImages) {
    if (!device || !swapchain || !pSwapchainImageCount) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkPs4Swapchain *sc = (VkPs4Swapchain *)swapchain;

    if (!pSwapchainImages) {
        *pSwapchainImageCount = sc->image_count;
        return VK_SUCCESS;
    }

    if (*pSwapchainImageCount < sc->image_count) {
        *pSwapchainImageCount = sc->image_count;
        return VK_INCOMPLETE;
    }

    for (uint32_t i = 0; i < sc->image_count; i++) {
        pSwapchainImages[i] = (VkImage)&sc->images[i];
    }
    *pSwapchainImageCount = sc->image_count;
    return VK_SUCCESS;
}

/* Asynchronous presents. vkQueuePresentKHR waited on the CPU for the frame's
 * rendering and then for the flip itself (sceGnmVideoOutSubmitFlipAndWait),
 * up to a vblank, on the caller's thread -- for an emulator that thread is
 * the one feeding the GPU, and the wait was a sixth of its time. The flip
 * now happens on a thread of its own; AcquireNextImageKHR waits for an image
 * the flips have released. VK_PS4_SYNC_FLIP=1: the old blocking present. */
#include <pthread.h>
#include <stdlib.h>
typedef struct { VkPs4Swapchain *sc; uint32_t idx; volatile uint32_t *label; uint32_t value; } FlipReq;
static FlipReq g_flipq[8];
static unsigned g_flip_head, g_flip_tail;
static pthread_mutex_t g_flip_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_flip_cv = PTHREAD_COND_INITIALIZER;
static int g_flip_async = -1;

static void *vk_ps4_flip_thread(void *arg)
{
    (void)arg;
    for (;;) {
        FlipReq r;
        pthread_mutex_lock(&g_flip_mu);
        while (g_flip_head == g_flip_tail)
            pthread_cond_wait(&g_flip_cv, &g_flip_mu);
        r = g_flipq[g_flip_tail % 8];
        pthread_mutex_unlock(&g_flip_mu);
        if (r.label) {
            const uint64_t t0 = vk_ps4_now_ns();
            while ((int32_t)(*r.label - r.value) < 0) {
                if (vk_ps4_now_ns() - t0 > 500000000ull) {
                    fprintf(stderr, "[vk-ps4] async flip: frame not done after 500 ms (label %u want %u), flipping\n",
                            (unsigned)*r.label, (unsigned)r.value);
                    break;
                }
                vk_ps4_sleep_us(50);
            }
        }
        GnmError e = sceGnmVideoOutSubmitFlipAndWait(&r.sc->video_out, r.idx,
                                                      (int64_t)r.sc->video_out.frame,
                                                      GNM_VIDEO_OUT_FLIP_VSYNC);
        if (e != GNM_ERROR_OK)
            vk_ps4_log("async flip: SubmitFlip FAILED 0x%08x (img=%u)", (unsigned)e, r.idx);
        r.sc->video_out.frame++;
        vk_ps4_prof_frame();
        __atomic_store_n(&r.sc->image_in_flight[r.idx], false, __ATOMIC_RELEASE);
        r.sc->image_fences[r.idx] = NULL;
        pthread_mutex_lock(&g_flip_mu);
        g_flip_tail++;
        pthread_cond_broadcast(&g_flip_cv);
        pthread_mutex_unlock(&g_flip_mu);
    }
    return NULL;
}

static int vk_ps4_flip_async(void)
{
    if (g_flip_async < 0) {
        const char *e = getenv("VK_PS4_SYNC_FLIP");
        g_flip_async = !(e && e[0] == '1');
        if (g_flip_async) {
            pthread_t t;
            pthread_attr_t a;
            pthread_attr_init(&a);
            pthread_attr_setstacksize(&a, 256 * 1024);
            if (pthread_create(&t, &a, vk_ps4_flip_thread, NULL) != 0)
                g_flip_async = 0;
            pthread_attr_destroy(&a);
        }
    }
    return g_flip_async;
}

VKAPI_ATTR VkResult VKAPI_CALL
vk_ps4_AcquireNextImageKHR(VkDevice device, VkSwapchainKHR swapchain, uint64_t timeout,
                           VkSemaphore semaphore, VkFence fence, uint32_t *pImageIndex) {
    VK_PS4_PROF(ACQUIRE);
    if (!swapchain || !pImageIndex) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkPs4Swapchain *sc = (VkPs4Swapchain *)swapchain;
    VK_PS4_TRACE_N(10, "AcquireNextImage: timeout=%llu sem=%p fence=%p",
                   (unsigned long long)timeout, (void *)semaphore, (void *)fence);
    if (sc->image_count == 0) {
        return VK_ERROR_SURFACE_LOST_KHR;
    }

    /* Find an available image.  An image is available if it is not
     * in-flight (image_in_flight[idx] == false).  If the caller
     * previously passed a fence, we check it as an optimization to
     * reclaim images whose GPU work has completed even before the
     * present call.  We search starting from current_image to
     * distribute load across buffers. */
    uint32_t acquired = sc->image_count;  /* invalid sentinel */
    for (uint32_t attempt = 0; attempt < sc->image_count; attempt++) {
        uint32_t idx = (sc->current_image + attempt) % sc->image_count;
        if (!sc->image_in_flight[idx]) {
            /* Image is free */
            acquired = idx;
            break;
        }
        /* Image is in-flight — check if its fence has been signaled.
         * If so, the GPU work is done and we can reclaim it early
         * (even before QueuePresentKHR clears the in-flight flag). */
        if (sc->image_fences[idx]) {
            VkPs4Fence *f = (VkPs4Fence *)sc->image_fences[idx];
            bool done = f->signaled;
            if (!done && f->label) {
                done = (*f->label == f->signal_value);
            }
            if (done) {
                sc->image_in_flight[idx] = false;
                sc->image_fences[idx] = NULL;
                acquired = idx;
                break;
            }
        }
    }

    if (acquired >= sc->image_count) {
        /* All images are in flight.  Wait for any one to become available.
         * Collect all in-flight fences and wait with waitAll=false so
         * we wait up to `timeout` for ANY fence, not the full timeout
         * per fence. */
        VkFence wait_fences[GNM_VIDEO_OUT_MAX_BUFFERS];
        uint32_t wait_count = 0;
        for (uint32_t i = 0; i < sc->image_count; i++) {
            if (sc->image_fences[i]) {
                wait_fences[wait_count++] = sc->image_fences[i];
            }
        }
        if (wait_count > 0) {
            VkResult wr = vk_ps4_WaitForFences(
                device, wait_count, wait_fences, VK_FALSE, timeout
            );
            if (wr != VK_SUCCESS) {
                return wr;  /* VK_TIMEOUT or error */
            }
            /* Find which fence signaled and reclaim its image. */
            for (uint32_t i = 0; i < sc->image_count; i++) {
                if (sc->image_fences[i]) {
                    VkPs4Fence *f = (VkPs4Fence *)sc->image_fences[i];
                    bool done = f->signaled;
                    if (!done && f->label) {
                        done = (*f->label == f->signal_value);
                    }
                    if (done) {
                        sc->image_in_flight[i] = false;
                        sc->image_fences[i] = NULL;
                        acquired = i;
                        break;
                    }
                }
            }
            if (acquired >= sc->image_count) {
                /* WaitForFences returned success but we didn't find
                 * a signaled fence — shouldn't happen, but handle it. */
                acquired = sc->current_image;
            }
        } else if (vk_ps4_flip_async()) {
            /* Images come back as their flips complete. */
            const uint64_t t0 = vk_ps4_now_ns();
            while (acquired >= sc->image_count) {
                for (uint32_t i = 0; i < sc->image_count; i++)
                    if (!__atomic_load_n(&sc->image_in_flight[i], __ATOMIC_ACQUIRE)) {
                        acquired = i;
                        break;
                    }
                if (acquired >= sc->image_count) {
                    if (vk_ps4_now_ns() - t0 > 50000000ull) {
                        /* An image acquired and never presented (a caller
                         * that gave up between the two) is never flipped:
                         * once the queued flips are done, nothing still in
                         * flight is the display's. */
                        static unsigned said;
                        pthread_mutex_lock(&g_flip_mu);
                        while (g_flip_head != g_flip_tail)
                            pthread_cond_wait(&g_flip_cv, &g_flip_mu);
                        pthread_mutex_unlock(&g_flip_mu);
                        vk_ps4_DeviceWaitIdle(device);
                        for (uint32_t i = 0; i < sc->image_count; i++)
                            __atomic_store_n(&sc->image_in_flight[i], false, __ATOMIC_RELEASE);
                        if (said++ < 8)
                            fprintf(stderr, "[vk-ps4] Acquire: no image back in 50 ms; reclaimed all\n");
                        acquired = sc->current_image;
                        break;
                    }
                    vk_ps4_sleep_us(100);
                }
            }
        } else {
            /* No fences to wait on (all semaphore-only sync).
             * Wait for all GPU work to complete before reusing the
             * image, since we have no per-image fence to wait on.
             * This is conservative but correct — without it, the GPU
             * may still be rendering to the buffer we're about to
             * hand back to the caller. */
            vk_ps4_DeviceWaitIdle(device);
            /* Clear all in-flight flags since the GPU is now idle. */
            for (uint32_t i = 0; i < sc->image_count; i++) {
                sc->image_in_flight[i] = false;
            }
            acquired = sc->current_image;
        }
    }

    /* Mark this image as in-flight */
    sc->image_in_flight[acquired] = true;
    sc->image_fences[acquired] = fence;  /* may be NULL */
    sc->current_image = (acquired + 1) % sc->image_count;
    *pImageIndex = acquired;

    /* Signal semaphore and fence.  Per Vulkan spec, the semaphore/fence
     * passed to AcquireNextImageKHR is signaled when the image is
     * available, which is now.  We only set the CPU-side signaled flag
     * — we do NOT increment signal_value or write the GPU label, because
     * QueueSubmit owns GPU-side signaling (EOP writes).  Touching
     * signal_value here would cause a double-increment if the caller
     * reuses the same fence/semaphore with QueueSubmit. */
    if (semaphore) {
        VkPs4Semaphore *sem = (VkPs4Semaphore *)semaphore;
        sem->signaled = true;
    }
    if (fence) {
        VkPs4Fence *f = (VkPs4Fence *)fence;
        f->signaled = true;
    }

    return VK_SUCCESS;
}

unsigned vk_ps4_dbg_frame;

VKAPI_ATTR VkResult VKAPI_CALL
vk_ps4_QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR *pPresentInfo) {
    VK_PS4_PROF(PRESENT);
    if (!queue || !pPresentInfo) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!pPresentInfo->pSwapchains || !pPresentInfo->pImageIndices) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkPs4Queue *q = (VkPs4Queue *)queue;

    /* Wait on semaphores.  On host, semaphores are CPU-tracked and
     * signaled synchronously by QueueSubmit, so we just reset them.
     * On Orbis, the GPU-side WaitMem in QueueSubmit ensures the GPU
     * has completed the semaphore's signaling work before we present. */
    /* The flip is a CPU call, so wait here for the rendering behind each
     * semaphore to finish first.  Flipping early showed unfinished frames
     * and set the buffer's VideoOut label to "displayed" while the GPU was
     * still queued to wait for that same label to clear (WaitUntilSafeFor
     * Rendering) -> the GPU hung on the second frame. */
    if (vk_ps4_flip_async() && pPresentInfo->swapchainCount == 1
        && pPresentInfo->waitSemaphoreCount <= 1) {
        FlipReq r;
        VkPs4Semaphore *sem = pPresentInfo->waitSemaphoreCount
            ? (VkPs4Semaphore *)pPresentInfo->pWaitSemaphores[0] : NULL;
        r.sc = (VkPs4Swapchain *)pPresentInfo->pSwapchains[0];
        r.idx = pPresentInfo->pImageIndices[0];
        r.label = NULL;
        r.value = 0;
        if (sem) {
            if (!sem->signaled && sem->label) {
                r.label = sem->label;
                r.value = sem->signal_value;
            }
            sem->signaled = false;
        }
        if (r.sc && r.idx < r.sc->image_count) {
            pthread_mutex_lock(&g_flip_mu);
            while (g_flip_head - g_flip_tail >= 8)
                pthread_cond_wait(&g_flip_cv, &g_flip_mu);
            g_flipq[g_flip_head % 8] = r;
            g_flip_head++;
            pthread_cond_broadcast(&g_flip_cv);
            pthread_mutex_unlock(&g_flip_mu);
        }
        sceGnmSubmitDone();
        (void)q;
        return VK_SUCCESS;
    }
    for (uint32_t s = 0; s < pPresentInfo->waitSemaphoreCount; s++) {
        VkPs4Semaphore *sem = (VkPs4Semaphore *)pPresentInfo->pWaitSemaphores[s];
        if (!sem) continue;
        if (!sem->signaled && sem->label) {
            const uint64_t t0 = vk_ps4_now_ns();
            bool warned = false;
            while (*sem->label != sem->signal_value) {
                if (!warned && vk_ps4_now_ns() - t0 > 2000000000ull) {
                    vk_ps4_log("QueuePresent: render semaphore %p label@%p not signaled after 2s (label=%u want=%u)",
                               (void *)sem, (void *)sem->label, *sem->label, sem->signal_value);
                    vk_ps4_dbg_dump_vo_labels("present stall");
                    warned = true;
                }
                vk_ps4_sleep_us(50);
            }
        }
        sem->signaled = false;
    }

    /* Submit flip for each swapchain.  After the flip completes
     * (sceGnmVideoOutSubmitFlipAndWait is blocking), the image is
     * no longer in flight — clear its fence so AcquireNextImageKHR
     * can reclaim it. */
    for (uint32_t i = 0; i < pPresentInfo->swapchainCount; i++) {
        VkPs4Swapchain *sc = (VkPs4Swapchain *)pPresentInfo->pSwapchains[i];
        if (!sc) continue;
        uint32_t image_index = pPresentInfo->pImageIndices[i];

        /* Submit flip for this buffer */
        if (image_index < sc->image_count) {
            vk_ps4_log("QueuePresent: flip img=%u frame=%lld",
                       image_index, (long long)sc->video_out.frame);
            {   /* DEBUG: what is actually in the buffer we are about to show? */
                static unsigned dbg_px;
                if (!vk_ps4_log_quiet && (dbg_px++ < 4 || dbg_px % 90 == 45)) {
                    const volatile uint32_t *px = (const volatile uint32_t *)
                        sceGnmVideoOutGetBuffer(&sc->video_out, image_index);
                    uint32_t w = sc->video_out.pitch, h = sc->video_out.height;
                    if (px)
                        vk_ps4_log("DBG present img=%u buf=%p rtbase=%p px[0]=%08x px[mid]=%08x px[last]=%08x",
                                   image_index, (const void *)px,
                                   sceGnmRtGetBaseAddr(&sc->images[image_index].gnm_rt),
                                   px[0], px[(h / 2) * w + w / 2], px[(uint64_t)w * h - 1]);
                }
            }
            {   /* DEBUG: save two consecutive presented frames for inspection */
                static unsigned dbg_shot;
                dbg_shot++;
                vk_ps4_dbg_frame = dbg_shot;
                /* After the frame grabs, stop per-frame logging and cb dumps so
                 * they do not distort FPS (touch /data/vkps4_verbose to keep). */
                if (dbg_shot == 205) {
                    FILE *v = fopen("/data/vkps4_verbose", "rb");
                    if (v) fclose(v); else vk_ps4_log_quiet = 1;
                }
                if (vk_ps4_debug_enabled &&
                    (dbg_shot == 200 || dbg_shot == 201 || dbg_shot == 900 || dbg_shot == 1800)) {
                    const void *buf = sceGnmVideoOutGetBuffer(&sc->video_out, image_index);
                    char path[64];
                    snprintf(path, sizeof(path), "/data/vkps4_frame_%u.raw", dbg_shot);
                    FILE *f = buf ? fopen(path, "wb") : NULL;
                    if (f) {
                        fwrite(buf, 4, (size_t)sc->video_out.pitch * sc->video_out.height, f);
                        fclose(f);
                        vk_ps4_log("DBG saved %s (%ux%u pitch %u)", path, sc->video_out.width,
                                   sc->video_out.height, sc->video_out.pitch);
                    }
                }
            }
            static int flip_mode = -1;
            if (flip_mode < 0) {
                /* VK_PS4_FLIP_MODE: 1 waits for vsync (up to a frame on the
                 * presenting thread); 2, the default, flips at the next
                 * hsync -- it may tear, and returns at once. */
                const char *e = getenv("VK_PS4_FLIP_MODE");
                flip_mode = e && *e ? atoi(e) : 1;   /* 2 (hsync) showed nothing */
            }
            static int no_wait = -1;
            if (no_wait < 0) {
                /* VK_PS4_FLIP_WAIT=1: wait for every flip, as before. By
                 * default a flip is submitted and not waited for; the
                 * present waits only to queue a second flip behind one
                 * still pending. With three images and at most one flip
                 * pending, the image handed out next is never the one on
                 * screen. The wait was up to a vblank on every present, on
                 * the thread that feeds the GPU. */
                const char *e = getenv("VK_PS4_FLIP_WAIT");
                no_wait = !(e && e[0] == '1') && sc->image_count >= 3
                          && sc->video_out.flipqueue;
            }
            GnmError flip_err;
            if (no_wait) {
                extern int32_t sceVideoOutSubmitFlip(int32_t, int32_t, uint32_t, int64_t);
                extern int32_t sceKernelWaitEqueue(void *, void *, int32_t, int32_t *, void *);
                static int pending;
                if (pending >= 1) {
                    uint8_t ev[64];
                    int32_t out = 0;
                    memset(ev, 0, sizeof ev);
                    if (sceKernelWaitEqueue((void *)sc->video_out.flipqueue, ev, 1, &out, NULL) == 0 && out > 0)
                        pending -= out > pending ? pending : out;
                    else
                        pending = 0;
                }
                flip_err = (GnmError)sceVideoOutSubmitFlip(sc->video_out.handle, (int32_t)image_index,
                                                           (uint32_t)flip_mode,
                                                           (int64_t)sc->video_out.frame);
                if (flip_err == GNM_ERROR_OK) {
                    pending++;
                    sc->video_out.frame += 1;   /* as SubmitFlipAndWait counts it */
                    sc->video_out.currentbuffer = (image_index + 1) % sc->video_out.numbuffers;
                }
            } else
                flip_err = sceGnmVideoOutSubmitFlipAndWait(
                    &sc->video_out, image_index, (int64_t)sc->video_out.frame,
                    flip_mode
                );
            if (flip_err != GNM_ERROR_OK)
                vk_ps4_log("QueuePresent: SubmitFlip FAILED 0x%08x (img=%u handle=%d)",
                           (unsigned)flip_err, image_index, sc->video_out.handle);
            sc->video_out.frame++;
            vk_ps4_log_raw("QueuePresent: flip done");
            vk_ps4_dbg_dump_vo_labels("after flip");
            vk_ps4_prof_frame();
            /* The flip is complete — the display engine is done
             * with the buffer.  Clear the in-flight tracking so
             * AcquireNextImageKHR can reclaim this image. */
            sc->image_in_flight[image_index] = false;
            sc->image_fences[image_index] = NULL;
        }
    }

    /* The system kills a suspended app that has not called SubmitDone
     * recently (GPU_FAULT_SUBMITDONE_TIMEOUT_IN_SUSPEND); once per present. */
    sceGnmSubmitDone();

    /* Signal semaphores (Vulkan 1.1+ via VkPresentTimesInfoGOOGLE etc.
     * Vulkan 1.0 VkPresentInfoKHR has no signal semaphores) */
    (void)q;
    return VK_SUCCESS;
}
