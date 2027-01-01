// Optional runtime-loaded GPU compute backend for blender-blood.
// Dynamically probes CUDA (nvcuda.dll / libcuda.so.1) and Vulkan
// (vulkan-1.dll / libvulkan.so.1 / libvulkan.dylib) with ZERO compile-time SDK
// dependencies. Always falls back cleanly to multi-threaded CPU rendering.

#include "render_mt.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
typedef HMODULE bb_lib_handle;
static bb_lib_handle bb_dlopen(const char *name) { return LoadLibraryA(name); }
static void *bb_dlsym(bb_lib_handle h, const char *sym) { return (void *)GetProcAddress(h, sym); }
static void bb_dlclose(bb_lib_handle h) { if (h) FreeLibrary(h); }
#else
#include <dlfcn.h>
typedef void *bb_lib_handle;
static bb_lib_handle bb_dlopen(const char *name) { return dlopen(name, RTLD_LAZY | RTLD_LOCAL); }
static void *bb_dlsym(bb_lib_handle h, const char *sym) { return dlsym(h, sym); }
static void bb_dlclose(bb_lib_handle h) { if (h) dlclose(h); }
#endif

// ---------------------------------------------------------------------------
// Minimal CUDA Driver API subset (ABI-stable across CUDA 11/12/13)
// ---------------------------------------------------------------------------

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef uint64_t CUdeviceptr;

#define CUDA_SUCCESS 0
#define CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT 16
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR 75
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR 76

typedef CUresult (*pfn_cuInit)(unsigned int flags);
typedef CUresult (*pfn_cuDeviceGetCount)(int *count);
typedef CUresult (*pfn_cuDeviceGet)(CUdevice *dev, int ordinal);
typedef CUresult (*pfn_cuDeviceGetName)(char *name, int len, CUdevice dev);
typedef CUresult (*pfn_cuDeviceTotalMem)(size_t *bytes, CUdevice dev);
typedef CUresult (*pfn_cuDeviceGetAttribute)(int *pi, int attrib, CUdevice dev);
typedef CUresult (*pfn_cuCtxCreate)(CUcontext *pctx, unsigned int flags, CUdevice dev);
typedef CUresult (*pfn_cuCtxDestroy)(CUcontext ctx);
typedef CUresult (*pfn_cuCtxSynchronize)(void);
typedef CUresult (*pfn_cuModuleLoadData)(CUmodule *module, const void *image);
typedef CUresult (*pfn_cuModuleUnload)(CUmodule hmod);
typedef CUresult (*pfn_cuModuleGetFunction)(CUfunction *hfunc, CUmodule hmod, const char *name);
typedef CUresult (*pfn_cuMemAlloc)(CUdeviceptr *dptr, size_t bytesize);
typedef CUresult (*pfn_cuMemFree)(CUdeviceptr dptr);
typedef CUresult (*pfn_cuMemcpyHtoD)(CUdeviceptr dst, const void *src, size_t bytecount);
typedef CUresult (*pfn_cuMemcpyDtoH)(void *dst, CUdeviceptr src, size_t bytecount);
typedef CUresult (*pfn_cuLaunchKernel)(
    CUfunction f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    void *hStream,
    void **kernelParams,
    void **extra
);

typedef struct {
    int probed;
    int available;
    int device_count;
    int sm_count;
    int cc_major;
    int cc_minor;
    uint64_t vram_mb;
    char name[256];
    bb_lib_handle lib;
    pfn_cuInit cuInit;
    pfn_cuDeviceGetCount cuDeviceGetCount;
    pfn_cuDeviceGet cuDeviceGet;
    pfn_cuDeviceGetName cuDeviceGetName;
    pfn_cuDeviceTotalMem cuDeviceTotalMem;
    pfn_cuDeviceGetAttribute cuDeviceGetAttribute;
    pfn_cuCtxCreate cuCtxCreate;
    pfn_cuCtxDestroy cuCtxDestroy;
    pfn_cuCtxSynchronize cuCtxSynchronize;
    pfn_cuModuleLoadData cuModuleLoadData;
    pfn_cuModuleUnload cuModuleUnload;
    pfn_cuModuleGetFunction cuModuleGetFunction;
    pfn_cuMemAlloc cuMemAlloc;
    pfn_cuMemFree cuMemFree;
    pfn_cuMemcpyHtoD cuMemcpyHtoD;
    pfn_cuMemcpyDtoH cuMemcpyDtoH;
    pfn_cuLaunchKernel cuLaunchKernel;
} bb_cuda_state;

static bb_cuda_state g_cuda;

static void bb_cuda_probe(void) {
    if (g_cuda.probed) return;
    g_cuda.probed = 1;

#if defined(_WIN32)
    g_cuda.lib = bb_dlopen("nvcuda.dll");
#elif defined(__linux__)
    g_cuda.lib = bb_dlopen("libcuda.so.1");
    if (!g_cuda.lib) g_cuda.lib = bb_dlopen("libcuda.so");
#else
    g_cuda.lib = NULL;
#endif
    if (!g_cuda.lib) return;

    g_cuda.cuInit = (pfn_cuInit)bb_dlsym(g_cuda.lib, "cuInit");
    g_cuda.cuDeviceGetCount = (pfn_cuDeviceGetCount)bb_dlsym(g_cuda.lib, "cuDeviceGetCount");
    g_cuda.cuDeviceGet = (pfn_cuDeviceGet)bb_dlsym(g_cuda.lib, "cuDeviceGet");
    g_cuda.cuDeviceGetName = (pfn_cuDeviceGetName)bb_dlsym(g_cuda.lib, "cuDeviceGetName");
    g_cuda.cuDeviceTotalMem = (pfn_cuDeviceTotalMem)bb_dlsym(g_cuda.lib, "cuDeviceTotalMem_v2");
    if (!g_cuda.cuDeviceTotalMem) {
        g_cuda.cuDeviceTotalMem = (pfn_cuDeviceTotalMem)bb_dlsym(g_cuda.lib, "cuDeviceTotalMem");
    }
    g_cuda.cuDeviceGetAttribute = (pfn_cuDeviceGetAttribute)bb_dlsym(g_cuda.lib, "cuDeviceGetAttribute");
    g_cuda.cuCtxCreate = (pfn_cuCtxCreate)bb_dlsym(g_cuda.lib, "cuCtxCreate_v2");
    if (!g_cuda.cuCtxCreate) g_cuda.cuCtxCreate = (pfn_cuCtxCreate)bb_dlsym(g_cuda.lib, "cuCtxCreate");
    g_cuda.cuCtxDestroy = (pfn_cuCtxDestroy)bb_dlsym(g_cuda.lib, "cuCtxDestroy_v2");
    if (!g_cuda.cuCtxDestroy) g_cuda.cuCtxDestroy = (pfn_cuCtxDestroy)bb_dlsym(g_cuda.lib, "cuCtxDestroy");
    g_cuda.cuCtxSynchronize = (pfn_cuCtxSynchronize)bb_dlsym(g_cuda.lib, "cuCtxSynchronize");
    g_cuda.cuModuleLoadData = (pfn_cuModuleLoadData)bb_dlsym(g_cuda.lib, "cuModuleLoadData");
    g_cuda.cuModuleUnload = (pfn_cuModuleUnload)bb_dlsym(g_cuda.lib, "cuModuleUnload");
    g_cuda.cuModuleGetFunction = (pfn_cuModuleGetFunction)bb_dlsym(g_cuda.lib, "cuModuleGetFunction");
    g_cuda.cuMemAlloc = (pfn_cuMemAlloc)bb_dlsym(g_cuda.lib, "cuMemAlloc_v2");
    if (!g_cuda.cuMemAlloc) g_cuda.cuMemAlloc = (pfn_cuMemAlloc)bb_dlsym(g_cuda.lib, "cuMemAlloc");
    g_cuda.cuMemFree = (pfn_cuMemFree)bb_dlsym(g_cuda.lib, "cuMemFree_v2");
    if (!g_cuda.cuMemFree) g_cuda.cuMemFree = (pfn_cuMemFree)bb_dlsym(g_cuda.lib, "cuMemFree");
    g_cuda.cuMemcpyHtoD = (pfn_cuMemcpyHtoD)bb_dlsym(g_cuda.lib, "cuMemcpyHtoD_v2");
    if (!g_cuda.cuMemcpyHtoD) g_cuda.cuMemcpyHtoD = (pfn_cuMemcpyHtoD)bb_dlsym(g_cuda.lib, "cuMemcpyHtoD");
    g_cuda.cuMemcpyDtoH = (pfn_cuMemcpyDtoH)bb_dlsym(g_cuda.lib, "cuMemcpyDtoH_v2");
    if (!g_cuda.cuMemcpyDtoH) g_cuda.cuMemcpyDtoH = (pfn_cuMemcpyDtoH)bb_dlsym(g_cuda.lib, "cuMemcpyDtoH");
    g_cuda.cuLaunchKernel = (pfn_cuLaunchKernel)bb_dlsym(g_cuda.lib, "cuLaunchKernel");

    if (!g_cuda.cuInit || !g_cuda.cuDeviceGetCount || !g_cuda.cuDeviceGet ||
        !g_cuda.cuCtxCreate || !g_cuda.cuModuleLoadData || !g_cuda.cuModuleGetFunction ||
        !g_cuda.cuMemAlloc || !g_cuda.cuMemFree || !g_cuda.cuMemcpyHtoD ||
        !g_cuda.cuMemcpyDtoH || !g_cuda.cuLaunchKernel || !g_cuda.cuCtxSynchronize) {
        bb_dlclose(g_cuda.lib);
        g_cuda.lib = NULL;
        return;
    }

    if (g_cuda.cuInit(0u) != CUDA_SUCCESS) return;
    int count = 0;
    if (g_cuda.cuDeviceGetCount(&count) != CUDA_SUCCESS || count <= 0) return;

    CUdevice dev = 0;
    if (g_cuda.cuDeviceGet(&dev, 0) != CUDA_SUCCESS) return;
    g_cuda.device_count = count;
    g_cuda.available = 1;
    if (g_cuda.cuDeviceGetName) {
        g_cuda.cuDeviceGetName(g_cuda.name, (int)sizeof(g_cuda.name) - 1, dev);
        g_cuda.name[sizeof(g_cuda.name) - 1] = '\0';
    }
    if (g_cuda.cuDeviceTotalMem) {
        size_t bytes = 0;
        if (g_cuda.cuDeviceTotalMem(&bytes, dev) == CUDA_SUCCESS) {
            g_cuda.vram_mb = (uint64_t)(bytes / (1024u * 1024u));
        }
    }
    if (g_cuda.cuDeviceGetAttribute) {
        g_cuda.cuDeviceGetAttribute(&g_cuda.sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
        g_cuda.cuDeviceGetAttribute(&g_cuda.cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        g_cuda.cuDeviceGetAttribute(&g_cuda.cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    }
}

static char *bb_read_text_file(const char *path) {
    if (!path || path[0] == '\0') return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0 || sz > 64L * 1024L * 1024L) { fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return NULL; }
    size_t n = fread(buf, 1u, (size_t)sz, f);
    fclose(f);
    if (n != (size_t)sz) { free(buf); return NULL; }
    buf[sz] = '\0';
    return buf;
}

static int bb_file_exists(const char *path) {
    if (!path || path[0] == '\0') return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

static const char *bb_find_ptx_path(void) {
    const char *env = getenv("BLENDER_BLOOD_PTX_PATH");
    if (env && bb_file_exists(env)) return env;
    if (bb_file_exists("pt_bvh.ptx")) return "pt_bvh.ptx";
    if (bb_file_exists("c/kernels/pt_bvh.ptx")) return "c/kernels/pt_bvh.ptx";
    return NULL;
}

static const char *bb_find_spv_path(void) {
    const char *env = getenv("BLENDER_BLOOD_SPV_PATH");
    if (env && bb_file_exists(env)) return env;
    if (bb_file_exists("pt_bvh.spv")) return "pt_bvh.spv";
    if (bb_file_exists("c/kernels/pt_bvh.spv")) return "c/kernels/pt_bvh.spv";
    return NULL;
}

static int bb_cuda_dispatch_pt(const bb_pt_job *job) {
    bb_cuda_probe();
    if (!g_cuda.available) return -1;
    const char *ptx_path = bb_find_ptx_path();
    if (!ptx_path) return -1;
    char *ptx_src = bb_read_text_file(ptx_path);
    if (!ptx_src) return -1;

    CUdevice dev = 0;
    CUcontext ctx = NULL;
    CUmodule mod = NULL;
    CUfunction fn = NULL;
    CUdeviceptr d_nodes = 0, d_tris = 0, d_tri_mats = 0, d_mats = 0;
    CUdeviceptr d_lights = 0, d_env = 0, d_params = 0, d_out = 0;
    int rc = -1;

    if (g_cuda.cuDeviceGet(&dev, 0) != CUDA_SUCCESS) goto cleanup;
    if (g_cuda.cuCtxCreate(&ctx, 0u, dev) != CUDA_SUCCESS) goto cleanup;
    if (g_cuda.cuModuleLoadData(&mod, ptx_src) != CUDA_SUCCESS) goto cleanup;
    if (g_cuda.cuModuleGetFunction(&fn, mod, "bb_pt_bvh_kernel") != CUDA_SUCCESS) goto cleanup;

    size_t nodes_bytes = job->node_count > 0 ? job->node_count * BB_PT_NODE_FLOATS * sizeof(float) : sizeof(float) * 8u;
    size_t tris_bytes = job->tri_count > 0 ? job->tri_count * BB_PT_TRI_FLOATS * sizeof(float) : sizeof(float) * 24u;
    size_t tm_bytes = job->tri_count > 0 ? job->tri_count * sizeof(int32_t) : sizeof(int32_t);
    size_t mats_bytes = job->mat_count > 0 ? job->mat_count * BB_PT_MAT_FLOATS * sizeof(float) : sizeof(float) * BB_PT_MAT_FLOATS;
    size_t lights_bytes = job->light_count > 0 ? job->light_count * BB_PT_LIGHT_FLOATS * sizeof(float) : sizeof(float) * 20u;
    size_t env_bytes = (job->env_rgb && job->env_w > 0 && job->env_h > 0)
        ? (size_t)job->env_w * (size_t)job->env_h * 3u * sizeof(float) : sizeof(float) * 3u;
    size_t params_bytes = BB_PT_PARAM_FLOATS * sizeof(float);
    size_t out_bytes = (size_t)job->width * (size_t)job->height * 4u;

    if (g_cuda.cuMemAlloc(&d_nodes, nodes_bytes) != CUDA_SUCCESS) goto cleanup;
    if (g_cuda.cuMemAlloc(&d_tris, tris_bytes) != CUDA_SUCCESS) goto cleanup;
    if (g_cuda.cuMemAlloc(&d_tri_mats, tm_bytes) != CUDA_SUCCESS) goto cleanup;
    if (g_cuda.cuMemAlloc(&d_mats, mats_bytes) != CUDA_SUCCESS) goto cleanup;
    if (g_cuda.cuMemAlloc(&d_lights, lights_bytes) != CUDA_SUCCESS) goto cleanup;
    if (g_cuda.cuMemAlloc(&d_env, env_bytes) != CUDA_SUCCESS) goto cleanup;
    if (g_cuda.cuMemAlloc(&d_params, params_bytes) != CUDA_SUCCESS) goto cleanup;
    if (g_cuda.cuMemAlloc(&d_out, out_bytes) != CUDA_SUCCESS) goto cleanup;

    if (job->nodes && job->node_count > 0) {
        if (g_cuda.cuMemcpyHtoD(d_nodes, job->nodes, nodes_bytes) != CUDA_SUCCESS) goto cleanup;
    }
    if (job->tris && job->tri_count > 0) {
        if (g_cuda.cuMemcpyHtoD(d_tris, job->tris, tris_bytes) != CUDA_SUCCESS) goto cleanup;
    }
    if (job->tri_mats && job->tri_count > 0) {
        if (g_cuda.cuMemcpyHtoD(d_tri_mats, job->tri_mats, tm_bytes) != CUDA_SUCCESS) goto cleanup;
    }
    if (job->mats && job->mat_count > 0) {
        if (g_cuda.cuMemcpyHtoD(d_mats, job->mats, mats_bytes) != CUDA_SUCCESS) goto cleanup;
    }
    if (job->lights && job->light_count > 0) {
        if (g_cuda.cuMemcpyHtoD(d_lights, job->lights, lights_bytes) != CUDA_SUCCESS) goto cleanup;
    }
    if (job->env_rgb && job->env_w > 0 && job->env_h > 0) {
        if (g_cuda.cuMemcpyHtoD(d_env, job->env_rgb, env_bytes) != CUDA_SUCCESS) goto cleanup;
    }
    if (g_cuda.cuMemcpyHtoD(d_params, job->params, params_bytes) != CUDA_SUCCESS) goto cleanup;

    uint32_t node_count = (uint32_t)job->node_count;
    uint32_t tri_count = (uint32_t)job->tri_count;
    uint32_t mat_count = (uint32_t)job->mat_count;
    uint32_t light_count = (uint32_t)job->light_count;
    uint32_t width = job->width;
    uint32_t height = job->height;
    uint32_t samples = job->samples == 0u ? 1u : job->samples;
    uint32_t bounces = job->bounces == 0u ? 1u : job->bounces;
    uint32_t seed = job->seed;
    uint32_t flags = job->flags;

    void *kargs[] = {
        &d_nodes, &node_count,
        &d_tris, &d_tri_mats, &tri_count,
        &d_mats, &mat_count,
        &d_lights, &light_count,
        &d_env, &d_params,
        &width, &height, &samples, &bounces, &seed, &flags,
        &d_out
    };

    unsigned int gx = (width + 15u) / 16u;
    unsigned int gy = (height + 15u) / 16u;
    if (g_cuda.cuLaunchKernel(fn, gx, gy, 1u, 16u, 16u, 1u, 0u, NULL, kargs, NULL) != CUDA_SUCCESS) goto cleanup;
    if (g_cuda.cuCtxSynchronize() != CUDA_SUCCESS) goto cleanup;
    if (g_cuda.cuMemcpyDtoH(job->out_rgba, d_out, out_bytes) != CUDA_SUCCESS) goto cleanup;
    rc = 0;

cleanup:
    if (d_out) g_cuda.cuMemFree(d_out);
    if (d_params) g_cuda.cuMemFree(d_params);
    if (d_env) g_cuda.cuMemFree(d_env);
    if (d_lights) g_cuda.cuMemFree(d_lights);
    if (d_mats) g_cuda.cuMemFree(d_mats);
    if (d_tri_mats) g_cuda.cuMemFree(d_tri_mats);
    if (d_tris) g_cuda.cuMemFree(d_tris);
    if (d_nodes) g_cuda.cuMemFree(d_nodes);
    if (mod && g_cuda.cuModuleUnload) g_cuda.cuModuleUnload(mod);
    if (ctx && g_cuda.cuCtxDestroy) g_cuda.cuCtxDestroy(ctx);
    free(ptx_src);
    return rc;
}

// ---------------------------------------------------------------------------
// Minimal Vulkan runtime loader (device discovery & SPIR-V readiness probe)
// ---------------------------------------------------------------------------

typedef void *VkInstance;
typedef void *VkPhysicalDevice;
typedef int VkResult;

typedef struct {
    uint32_t sType;
    const void *pNext;
    const char *pApplicationName;
    uint32_t applicationVersion;
    const char *pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
} bb_VkApplicationInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    uint32_t flags;
    const bb_VkApplicationInfo *pApplicationInfo;
    uint32_t enabledLayerCount;
    const char *const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char *const *ppEnabledExtensionNames;
} bb_VkInstanceCreateInfo;

typedef struct {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType;
    char deviceName[256];
    uint8_t pipelineCacheUUID[16];
    uint8_t pad[512]; // generous buffer for VkPhysicalDeviceLimits + SparseProperties
} bb_VkPhysicalDeviceProperties;

typedef VkResult (*pfn_vkCreateInstance)(const bb_VkInstanceCreateInfo *ci, const void *alloc, VkInstance *inst);
typedef void (*pfn_vkDestroyInstance)(VkInstance inst, const void *alloc);
typedef VkResult (*pfn_vkEnumeratePhysicalDevices)(VkInstance inst, uint32_t *count, VkPhysicalDevice *devs);
typedef void (*pfn_vkGetPhysicalDeviceProperties)(VkPhysicalDevice dev, bb_VkPhysicalDeviceProperties *props);

typedef struct {
    int probed;
    int available;
    uint32_t device_count;
    uint32_t device_type;
    uint32_t api_major;
    uint32_t api_minor;
    char name[256];
    bb_lib_handle lib;
} bb_vulkan_state;

static bb_vulkan_state g_vk;

static void bb_vulkan_probe(void) {
    if (g_vk.probed) return;
    g_vk.probed = 1;

#if defined(_WIN32)
    g_vk.lib = bb_dlopen("vulkan-1.dll");
#elif defined(__APPLE__)
    g_vk.lib = bb_dlopen("libvulkan.1.dylib");
    if (!g_vk.lib) g_vk.lib = bb_dlopen("libvulkan.dylib");
    if (!g_vk.lib) g_vk.lib = bb_dlopen("/usr/local/lib/libvulkan.1.dylib");
    if (!g_vk.lib) g_vk.lib = bb_dlopen("/opt/homebrew/lib/libvulkan.1.dylib");
#else
    g_vk.lib = bb_dlopen("libvulkan.so.1");
    if (!g_vk.lib) g_vk.lib = bb_dlopen("libvulkan.so");
#endif
    if (!g_vk.lib) return;

    pfn_vkCreateInstance create_inst = (pfn_vkCreateInstance)bb_dlsym(g_vk.lib, "vkCreateInstance");
    pfn_vkDestroyInstance destroy_inst = (pfn_vkDestroyInstance)bb_dlsym(g_vk.lib, "vkDestroyInstance");
    pfn_vkEnumeratePhysicalDevices enum_devs = (pfn_vkEnumeratePhysicalDevices)bb_dlsym(g_vk.lib, "vkEnumeratePhysicalDevices");
    pfn_vkGetPhysicalDeviceProperties get_props = (pfn_vkGetPhysicalDeviceProperties)bb_dlsym(g_vk.lib, "vkGetPhysicalDeviceProperties");
    if (!create_inst || !destroy_inst || !enum_devs || !get_props) {
        bb_dlclose(g_vk.lib);
        g_vk.lib = NULL;
        return;
    }

    bb_VkApplicationInfo app;
    memset(&app, 0, sizeof(app));
    app.sType = 0u; // VK_STRUCTURE_TYPE_APPLICATION_INFO
    app.pApplicationName = "blender-blood";
    app.pEngineName = "blender-blood";
    app.apiVersion = (1u << 22) | (1u << 12); // Vulkan 1.1

    bb_VkInstanceCreateInfo ci;
    memset(&ci, 0, sizeof(ci));
    ci.sType = 1u; // VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
    ci.pApplicationInfo = &app;

    VkInstance inst = NULL;
    if (create_inst(&ci, NULL, &inst) != 0 || !inst) return;

    uint32_t count = 0;
    if (enum_devs(inst, &count, NULL) == 0 && count > 0) {
        VkPhysicalDevice devs[16];
        uint32_t take = count > 16u ? 16u : count;
        if (enum_devs(inst, &take, devs) == 0 && take > 0) {
            bb_VkPhysicalDeviceProperties props;
            memset(&props, 0, sizeof(props));
            get_props(devs[0], &props);
            g_vk.available = 1;
            g_vk.device_count = count;
            g_vk.device_type = props.deviceType;
            g_vk.api_major = (props.apiVersion >> 22) & 0x7fu;
            g_vk.api_minor = (props.apiVersion >> 12) & 0x3ffu;
            strncpy(g_vk.name, props.deviceName, sizeof(g_vk.name) - 1);
            g_vk.name[sizeof(g_vk.name) - 1] = '\0';
        }
    }
    destroy_inst(inst, NULL);
}

// ---------------------------------------------------------------------------
// Public C probe & dispatch API
// ---------------------------------------------------------------------------

int32_t bb_gpu_cuda_available(void) {
    bb_cuda_probe();
    return g_cuda.available ? 1 : 0;
}

int32_t bb_gpu_vulkan_available(void) {
    bb_vulkan_probe();
    return g_vk.available ? 1 : 0;
}

int32_t bb_gpu_metal_available(void) {
#if defined(__APPLE__)
    return bb_metal_probe(NULL) ? 1 : 0;
#else
    return 0;
#endif
}

int32_t bb_gpu_metal_hwrt_enabled(void) {
#if defined(__APPLE__)
    return bb_metal_hwrt_enabled();
#else
    return 0;
#endif
}

uint64_t bb_gpu_metal_blas_cache_hits(void) {
#if defined(__APPLE__)
    return bb_metal_blas_cache_hits();
#else
    return 0u;
#endif
}

uint64_t bb_gpu_metal_blas_builds(void) {
#if defined(__APPLE__)
    return bb_metal_blas_builds();
#else
    return 0u;
#endif
}

void bb_gpu_metal_set_hwrt_override(int32_t mode) {
#if defined(__APPLE__)
    bb_metal_set_hwrt_override(mode);
#else
    (void)mode;
#endif
}

void bb_svgf_reset_history(void) {
#if defined(__APPLE__)
    bb_metal_svgf_reset();
#endif
    bb_cpu_svgf_reset();
}

uint64_t bb_gpu_metal_tex_cache_hits(void) {
#if defined(__APPLE__)
    return bb_metal_tex_cache_hits();
#else
    return 0u;
#endif
}

int32_t bb_gpu_active_backend_id(int32_t backend_req) {
    int metal_ok = bb_gpu_metal_available();
    bb_cuda_probe();
    bb_vulkan_probe();
    int has_ptx = (bb_find_ptx_path() != NULL);
    int has_spv = (bb_find_spv_path() != NULL);
    (void)has_spv;

    if (backend_req == BB_BACKEND_CPU) return BB_BACKEND_CPU;
    if (backend_req == BB_BACKEND_METAL) {
        return metal_ok ? BB_BACKEND_METAL : BB_BACKEND_CPU;
    }
    if (backend_req == BB_BACKEND_CUDA) {
        return (g_cuda.available && has_ptx) ? BB_BACKEND_CUDA : BB_BACKEND_CPU;
    }
    if (backend_req == BB_BACKEND_VULKAN) {
        // Vulkan compute pipeline dispatch is staged via pt_bvh.comp/spv; falls back to CPU until descriptor runtime is built.
        return BB_BACKEND_CPU;
    }
#if defined(__APPLE__)
    if (metal_ok) return BB_BACKEND_METAL;
#endif
    if (g_cuda.available && has_ptx) return BB_BACKEND_CUDA;
    return BB_BACKEND_CPU;
}

int32_t bb_gpu_dispatch_pt_tex(
    const bb_pt_job *job,
    const uint8_t *tex_data,
    size_t tex_data_bytes,
    const uint32_t *tex_meta,
    uint32_t tex_count,
    int32_t backend_req
) {
    if (!job || backend_req == BB_BACKEND_CPU) return -1;
#if defined(__APPLE__)
    if (backend_req == BB_BACKEND_AUTO || backend_req == BB_BACKEND_METAL) {
        if (bb_metal_render_pt_tex(job, tex_data, tex_data_bytes, tex_meta, tex_count) == 0) {
            return 0;
        }
        if (backend_req == BB_BACKEND_METAL) {
            return -1;
        }
    }
#else
    (void)tex_data;
    (void)tex_data_bytes;
    (void)tex_meta;
    (void)tex_count;
    if (backend_req == BB_BACKEND_METAL) return -1;
#endif
    if (backend_req == BB_BACKEND_AUTO || backend_req == BB_BACKEND_CUDA) {
        if (tex_count == 0u && bb_cuda_dispatch_pt(job) == 0) {
            return 0;
        }
    }
    // Vulkan SPIR-V descriptor/command-buffer execution falls back to multi-threaded CPU.
    return -1;
}

int32_t bb_gpu_dispatch_pt(const bb_pt_job *job, int32_t backend_req) {
    if (!job) return -1;
    return bb_gpu_dispatch_pt_tex(
        job,
        job->tex_data,
        job->tex_data_bytes,
        job->tex_meta,
        job->tex_count,
        backend_req
    );
}

static void bb_json_escape(const char *src, char *dst, size_t cap) {
    size_t j = 0;
    for (size_t i = 0; src && src[i] != '\0' && j + 2 < cap; ++i) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') {
            if (j + 3 >= cap) break;
            dst[j++] = '\\';
            dst[j++] = (char)c;
        } else if (c >= 32u && c < 127u) {
            dst[j++] = (char)c;
        }
    }
    dst[j] = '\0';
}

int32_t bb_gpu_probe_json(uint8_t *out_buf, size_t out_cap) {
    if (!out_buf || out_cap < 64u) return -1;
    bb_metal_info mi;
    memset(&mi, 0, sizeof(mi));
#if defined(__APPLE__)
    bb_metal_probe(&mi);
#endif
    bb_cuda_probe();
    bb_vulkan_probe();
    const char *ptx = bb_find_ptx_path();
    const char *spv = bb_find_spv_path();
    const char *mt_name = (bb_mt_backend_id() == 2) ? "win32" : "pthreads";
    uint32_t cpus = bb_mt_cpu_count();
    int32_t active = bb_gpu_active_backend_id(BB_BACKEND_AUTO);
    const char *active_name = (active == BB_BACKEND_METAL) ? "metal" :
                              (active == BB_BACKEND_CUDA) ? "cuda" :
                              (active == BB_BACKEND_VULKAN ? "vulkan" : "cpu");

    char metal_name_esc[320];
    char cuda_name_esc[320];
    char vk_name_esc[320];
    bb_json_escape(mi.name, metal_name_esc, sizeof(metal_name_esc));
    bb_json_escape(g_cuda.name, cuda_name_esc, sizeof(cuda_name_esc));
    bb_json_escape(g_vk.name, vk_name_esc, sizeof(vk_name_esc));

    int32_t hwrt_on = bb_gpu_metal_hwrt_enabled();
    int n = snprintf(
        (char *)out_buf, out_cap,
        "{\"cpu_threads\":%u,\"thread_backend\":\"%s\",\"active_backend\":\"%s\","
        "\"metal\":{\"available\":%s,\"name\":\"%s\",\"working_set_mb\":%llu,"
        "\"max_buffer_mb\":%llu,\"unified_memory\":%s,\"raytracing_hw\":%s,\"hwrt_enabled\":%s,\"kernel_ready\":%s},"
        "\"cuda\":{\"available\":%s,\"device_count\":%d,\"name\":\"%s\",\"vram_mb\":%llu,"
        "\"sm_count\":%d,\"compute\":\"%d.%d\",\"ptx_ready\":%s},"
        "\"vulkan\":{\"available\":%s,\"device_count\":%u,\"name\":\"%s\","
        "\"api\":\"%u.%u\",\"spv_ready\":%s}}",
        cpus, mt_name, active_name,
        mi.available ? "true" : "false", metal_name_esc,
        (unsigned long long)mi.working_set_mb, (unsigned long long)mi.max_buffer_mb,
        mi.unified_memory ? "true" : "false", mi.raytracing_hw ? "true" : "false",
        hwrt_on ? "true" : "false",
        mi.kernel_ready ? "true" : "false",
        g_cuda.available ? "true" : "false", g_cuda.device_count, cuda_name_esc,
        (unsigned long long)g_cuda.vram_mb, g_cuda.sm_count, g_cuda.cc_major, g_cuda.cc_minor,
        ptx ? "true" : "false",
        g_vk.available ? "true" : "false", g_vk.device_count, vk_name_esc,
        g_vk.api_major, g_vk.api_minor,
        spv ? "true" : "false"
    );
    if (n < 0 || (size_t)n >= out_cap) return -1;
    return n;
}
