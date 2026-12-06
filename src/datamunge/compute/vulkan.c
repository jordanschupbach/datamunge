/** @file vulkan.c
 *  @brief Native Vulkan compute with explicit buffers, transfers, and SPIR-V pipelines. */
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include "gpu.h"

#ifdef DATAMUNGE_ENABLE_VULKAN
#include <stdbool.h>
#include <vulkan/vulkan.h>

/** @brief Instance, device, and synchronous compute queue owned by one C context. */
typedef struct VulkanDevice {
  VkInstance instance;                       /**< Owned Vulkan instance. */
  VkDevice device;                            /**< Logical device. */
  VkQueue queue;                              /**< Compute queue serialized by Context. */
  VkCommandPool commands;                     /**< Owner of the reusable command buffer. */
  VkCommandBuffer command;                    /**< Reset between submissions. */
  VkFence fence;                              /**< Fence for the previous submission. */
  VkPhysicalDeviceProperties properties;      /**< Device name and execution limits. */
  VkPhysicalDeviceMemoryProperties memory;    /**< Device heaps and available memory types. */
} VulkanDevice;

/** @brief Bound buffer and padded memory owned by a retained Vulkan context. */
typedef struct VulkanMemory {
  VkDevice device;                   /**< Allocating logical device. */
  VkBuffer buffer;                   /**< Storage or staging buffer. */
  VkDeviceMemory memory;             /**< Bound memory. */
  VkDeviceSize size;                 /**< Padded buffer length. */
  VkMemoryPropertyFlags properties;  /**< Properties of the selected memory type. */
} VulkanMemory;

/** @brief Compiled pipeline and reusable descriptor resources. */
typedef struct VulkanProgram {
  VkDevice device;                      /**< Owner retained via the outer C program. */
  VkShaderModule shader;                /**< Shader compiled from SPIR-V. */
  VkDescriptorSetLayout descriptors;     /**< Sequential storage-buffer bindings. */
  VkPipelineLayout layout;              /**< Pipeline's descriptors and push constants. */
  VkPipeline pipeline;                  /**< Native compute pipeline. */
  VkDescriptorPool pool;                /**< Optional descriptor-set owner. */
  VkDescriptorSet set;                  /**< Updated before each synchronous launch. */
} VulkanProgram;

/** @brief Preserve the operation and driver result when a Vulkan call fails. */
static datamunge_status check(VkResult result, const char* operation) {
  return result == VK_SUCCESS ? DATAMUNGE_OK :
      datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s failed (VkResult %d)", operation, (int)result);
}

/** @brief Create a window-independent Vulkan 1.3 instance. */
static datamunge_status open_instance(VkInstance* out) {
  const VkApplicationInfo application = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "datamunge compute",
      .apiVersion = VK_API_VERSION_1_3};
  const VkInstanceCreateInfo create = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &application};
  return check(vkCreateInstance(&create, NULL, out), "vkCreateInstance");
}

/** @brief Enumerate devices with or without filling the caller's array. */
static datamunge_status enumerate(VkInstance instance, uint32_t* count, VkPhysicalDevice* devices) {
  return check(vkEnumeratePhysicalDevices(instance, count, devices), "vkEnumeratePhysicalDevices");
}

datamunge_status datamunge_compute_vulkan_device_count(uint32_t* out) {
  VkInstance instance = VK_NULL_HANDLE;
  DATAMUNGE_TRY(open_instance(&instance));
  uint32_t count = 0;
  const datamunge_status status = enumerate(instance, &count, NULL);
  vkDestroyInstance(instance, NULL);
  if (status == DATAMUNGE_OK) *out = count;
  return status;
}

/** @brief Select one physical device from the list returned by the loader. */
static datamunge_status select_physical(VkInstance instance, uint32_t index, VkPhysicalDevice* out) {
  uint32_t count = 0;
  DATAMUNGE_TRY(enumerate(instance, &count, NULL));
  if (index >= count) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Vulkan device index unavailable");
  VkPhysicalDevice* devices = datamunge_calloc(count, sizeof(*devices));
  if (!devices) return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating Vulkan device list");
  datamunge_status status = enumerate(instance, &count, devices);
  if (status == DATAMUNGE_OK) {
    if (index >= count) status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Vulkan device index unavailable");
    else *out = devices[index];
  }
  datamunge_free(devices);
  return status;
}

/** @brief Return the first nonempty compute-capable queue family. */
static datamunge_status select_family(VkPhysicalDevice physical, uint32_t* out) {
  uint32_t count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, NULL);
  VkQueueFamilyProperties* queues = datamunge_calloc(count, sizeof(*queues));
  if (!queues) return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating Vulkan queue list");
  vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, queues);
  for (uint32_t i = 0; i < count; ++i) {
    if (queues[i].queueCount && (queues[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
      *out = i;
      datamunge_free(queues);
      return DATAMUNGE_OK;
    }
  }
  datamunge_free(queues);
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "no Vulkan compute queue");
}

/** @brief Initialize the logical device and its reusable command objects. */
static datamunge_status initialize(VulkanDevice* d, uint32_t index) {
  DATAMUNGE_TRY(open_instance(&d->instance));
  VkPhysicalDevice physical = VK_NULL_HANDLE;
  DATAMUNGE_TRY(select_physical(d->instance, index, &physical));
  vkGetPhysicalDeviceProperties(physical, &d->properties);
  if (d->properties.apiVersion < VK_API_VERSION_1_3)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Vulkan compute requires device API 1.3");
  vkGetPhysicalDeviceMemoryProperties(physical, &d->memory);
  uint32_t family = 0;
  DATAMUNGE_TRY(select_family(physical, &family));
  const float priority = 1;
  const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = family,
      .queueCount = 1, .pQueuePriorities = &priority};
  VkPhysicalDeviceFeatures supported;
  vkGetPhysicalDeviceFeatures(physical, &supported);
  const VkPhysicalDeviceFeatures enabled = {
      .shaderFloat64 = supported.shaderFloat64, .shaderInt64 = supported.shaderInt64,
      .shaderInt16 = supported.shaderInt16};
  const VkDeviceCreateInfo create = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue, .pEnabledFeatures = &enabled};
  DATAMUNGE_TRY(check(vkCreateDevice(physical, &create, NULL, &d->device), "vkCreateDevice"));
  vkGetDeviceQueue(d->device, family, 0, &d->queue);
  const VkCommandPoolCreateInfo pool = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
  DATAMUNGE_TRY(check(vkCreateCommandPool(d->device, &pool, NULL, &d->commands), "vkCreateCommandPool"));
  const VkCommandBufferAllocateInfo buffer = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = d->commands,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
  DATAMUNGE_TRY(check(vkAllocateCommandBuffers(d->device, &buffer, &d->command), "vkAllocateCommandBuffers"));
  const VkFenceCreateInfo fence = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  return check(vkCreateFence(d->device, &fence, NULL, &d->fence), "vkCreateFence");
}

/** @brief Wait for and release all device objects, including on partial initialization. */
static void release_device(void* device) {
  VulkanDevice* d = device;
  if (d->device) {
    (void)vkDeviceWaitIdle(d->device);
    if (d->fence) vkDestroyFence(d->device, d->fence, NULL);
    if (d->commands) vkDestroyCommandPool(d->device, d->commands, NULL);
    vkDestroyDevice(d->device, NULL);
  }
  if (d->instance) vkDestroyInstance(d->instance, NULL);
  datamunge_free(d);
}

/** @brief Create an owning native device or unwind all partially initialized resources. */
static datamunge_status create_device(uint32_t index, VulkanDevice** out) {
  VulkanDevice* d = datamunge_calloc(1, sizeof(*d));
  if (!d) {
    datamunge_error(DATAMUNGE_NO_MEMORY, "allocating Vulkan device metadata");
    return DATAMUNGE_NO_MEMORY;
  }
  const datamunge_status status = initialize(d, index);
  if (status == DATAMUNGE_OK) *out = d;
  else release_device(d);
  return status;
}

datamunge_status datamunge_compute_vulkan_probe(uint32_t index, char name[256]) {
  VulkanDevice* d = NULL;
  DATAMUNGE_TRY(create_device(index, &d));
  memcpy(name, d->properties.deviceName, 255);
  name[255] = '\0';
  release_device(d);
  return DATAMUNGE_OK;
}

/** @brief Pad an actual allocation or transfer to Vulkan's four-byte granularity. */
static datamunge_status padded(size_t bytes, size_t* out) {
  if (bytes > SIZE_MAX - 3) return datamunge_error(DATAMUNGE_OVERFLOW, "Vulkan buffer size overflow");
  *out = bytes ? (bytes + 3) & ~(size_t)3 : 4;
  return DATAMUNGE_OK;
}

/** @brief Release a buffer before releasing its bound memory. */
static void clear_memory(const VulkanMemory* memory) {
  if (memory->buffer) vkDestroyBuffer(memory->device, memory->buffer, NULL);
  if (memory->memory) vkFreeMemory(memory->device, memory->memory, NULL);
}

/** @brief Release an owning buffer handle. */
static void release_allocation(void* allocation) {
  clear_memory(allocation);
  datamunge_free(allocation);
}

/** @brief Select device-local storage or host-visible staging, preferring coherent staging. */
static int memory_type(const VulkanDevice* d, uint32_t bits, bool staging) {
  const VkMemoryPropertyFlags required =
      staging ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  int selected = -1;
  for (uint32_t i = 0; i < d->memory.memoryTypeCount; ++i) {
    const VkMemoryPropertyFlags flags = d->memory.memoryTypes[i].propertyFlags;
    if ((bits & (1u << i)) && (flags & required) == required) {
      selected = (int)i;
      if (!staging || (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) break;
    }
  }
  return selected;
}

/** @brief Create and bind a Vulkan buffer with the requested memory properties. */
static datamunge_status bind_memory(const VulkanDevice* d, bool staging, VulkanMemory* memory) {
  const VkBufferCreateInfo buffer = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = memory->size,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               (staging ? 0u : VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
  DATAMUNGE_TRY(check(vkCreateBuffer(d->device, &buffer, NULL, &memory->buffer), "vkCreateBuffer"));
  VkMemoryRequirements requirements;
  vkGetBufferMemoryRequirements(d->device, memory->buffer, &requirements);
  const int index = memory_type(d, requirements.memoryTypeBits, staging);
  if (index < 0) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Vulkan device lacks required buffer memory type");
  memory->properties = d->memory.memoryTypes[index].propertyFlags;
  const VkMemoryAllocateInfo allocation = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = requirements.size,
      .memoryTypeIndex = (uint32_t)index};
  DATAMUNGE_TRY(check(vkAllocateMemory(d->device, &allocation, NULL, &memory->memory), "vkAllocateMemory"));
  return check(vkBindBufferMemory(d->device, memory->buffer, memory->memory, 0), "vkBindBufferMemory");
}

/** @brief Allocate both the host bookkeeping and native memory for a padded buffer. */
static datamunge_status new_memory(const VulkanDevice* d, size_t bytes, bool staging, VulkanMemory** out) {
  size_t size = 0;
  DATAMUNGE_TRY(padded(bytes, &size));
  VulkanMemory* memory = datamunge_calloc(1, sizeof(*memory));
  if (!memory) return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating Vulkan buffer metadata");
  memory->device = d->device;
  memory->size = size;
  const datamunge_status status = bind_memory(d, staging, memory);
  if (status == DATAMUNGE_OK) *out = memory;
  else release_allocation(memory);
  return status;
}

/** @brief Allocate device-local storage. */
static datamunge_status allocate(void* device, size_t bytes, void** out) {
  VulkanMemory* memory = NULL;
  DATAMUNGE_TRY(new_memory(device, bytes, false, &memory));
  *out = memory;
  return DATAMUNGE_OK;
}

/** @brief Confirm that an allocation view belongs to this exact logical device. */
static datamunge_status view(const VulkanDevice* d, datamunge_compute_GpuArgument argument,
                             const VulkanMemory** out) {
  const VulkanMemory* memory = argument.allocation;
  if (!memory || memory->device != d->device || argument.offset > memory->size ||
      argument.size > memory->size - argument.offset)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "foreign or invalid Vulkan buffer view");
  *out = memory;
  return DATAMUNGE_OK;
}

/** @brief Prepare the reusable command buffer for one synchronous submission. */
static datamunge_status begin(const VulkanDevice* d) {
  DATAMUNGE_TRY(check(vkResetCommandBuffer(d->command, 0), "vkResetCommandBuffer"));
  const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
  return check(vkBeginCommandBuffer(d->command, &info), "vkBeginCommandBuffer");
}

/** @brief Submit a recorded sequence and wait for its fence. */
static datamunge_status submit(const VulkanDevice* d) {
  DATAMUNGE_TRY(check(vkEndCommandBuffer(d->command), "vkEndCommandBuffer"));
  DATAMUNGE_TRY(check(vkResetFences(d->device, 1, &d->fence), "vkResetFences"));
  const VkSubmitInfo info = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &d->command};
  DATAMUNGE_TRY(check(vkQueueSubmit(d->queue, 1, &info, d->fence), "vkQueueSubmit"));
  return check(vkWaitForFences(d->device, 1, &d->fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
}

/** @brief Copy one aligned range and wait for the device to finish. */
static datamunge_status copy_range(const VulkanDevice* d, VkBuffer target, VkBuffer source, VkBufferCopy region) {
  DATAMUNGE_TRY(begin(d));
  vkCmdCopyBuffer(d->command, source, target, 1, &region);
  return submit(d);
}

/** @brief Map staging data, invalidate existing contents and flush host writes as necessary.
 *  A null source in write mode selects a constant byte fill. */
static datamunge_status map_range(const VulkanMemory* staging, size_t offset, size_t bytes,
                                  void* target, const void* source, uint8_t byte, bool write, bool preserve) {
  void* address = NULL;
  DATAMUNGE_TRY(check(vkMapMemory(staging->device, staging->memory, 0, VK_WHOLE_SIZE, 0, &address), "vkMapMemory"));
  const VkMappedMemoryRange range = {
      .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, .memory = staging->memory, .size = VK_WHOLE_SIZE};
  const bool coherent = (staging->properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
  datamunge_status status = DATAMUNGE_OK;
  if ((!write || preserve) && !coherent)
    status = check(vkInvalidateMappedMemoryRanges(staging->device, 1, &range), "vkInvalidateMappedMemoryRanges");
  if (status == DATAMUNGE_OK) {
    uint8_t* data = (uint8_t*)address + offset;
    if (!write) memcpy(target, data, bytes);
    else if (source) memcpy(data, source, bytes);
    else memset(data, byte, bytes);
    if (write && !coherent)
      status = check(vkFlushMappedMemoryRanges(staging->device, 1, &range), "vkFlushMappedMemoryRanges");
  }
  vkUnmapMemory(staging->device, staging->memory);
  return status;
}

/** @brief Compute the aligned window containing the requested byte range. */
static datamunge_status aligned_window(const VulkanMemory* memory, size_t offset, size_t bytes,
                                       size_t* low, size_t* size) {
  *low = offset & ~(size_t)3;
  DATAMUNGE_TRY(padded(offset - *low + bytes, size));
  if (*low > memory->size || *size > memory->size - *low)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Vulkan aligned transfer bounds");
  return DATAMUNGE_OK;
}

/** @brief Write bytes through staging, preserving the edge bytes of an unaligned write. */
static datamunge_status write_range(const VulkanDevice* d, const VulkanMemory* target, size_t offset,
                                    const void* source, uint8_t byte, size_t bytes) {
  size_t low = 0, size = 0;
  DATAMUNGE_TRY(aligned_window(target, offset, bytes, &low, &size));
  const bool preserve = low != offset || size != bytes;
  VulkanMemory staging = {.device = d->device, .size = size};
  datamunge_status status = bind_memory(d, true, &staging);
  if (status == DATAMUNGE_OK && preserve)
    status = copy_range(d, staging.buffer, target->buffer, (VkBufferCopy){low, 0, size});
  if (status == DATAMUNGE_OK)
    status = map_range(&staging, offset - low, bytes, NULL, source, byte, true, preserve);
  if (status == DATAMUNGE_OK)
    status = copy_range(d, target->buffer, staging.buffer, (VkBufferCopy){0, low, size});
  clear_memory(&staging);
  return status;
}

/** @brief Transfer host bytes into the device. */
static datamunge_status upload(void* device, datamunge_compute_GpuArgument dst, const void* source, size_t bytes) {
  if (!bytes) return DATAMUNGE_OK;
  const VulkanMemory* target = NULL;
  DATAMUNGE_TRY(view(device, dst, &target));
  return write_range(device, target, dst.offset, source, 0, bytes);
}

/** @brief Transfer device bytes back to the host, handling unaligned views. */
static datamunge_status download(void* device, void* target, datamunge_compute_GpuArgument src, size_t bytes) {
  if (!bytes) return DATAMUNGE_OK;
  const VulkanDevice* d = device;
  const VulkanMemory* source = NULL;
  DATAMUNGE_TRY(view(d, src, &source));
  size_t low = 0, size = 0;
  DATAMUNGE_TRY(aligned_window(source, src.offset, bytes, &low, &size));
  VulkanMemory staging = {.device = d->device, .size = size};
  datamunge_status status = bind_memory(d, true, &staging);
  if (status == DATAMUNGE_OK)
    status = copy_range(d, staging.buffer, source->buffer, (VkBufferCopy){low, 0, size});
  if (status == DATAMUNGE_OK)
    status = map_range(&staging, src.offset - low, bytes, target, NULL, 0, false, false);
  clear_memory(&staging);
  return status;
}

/** @brief Copy aligned device views, rejecting overlapping ranges within one allocation. */
static datamunge_status copy(void* device, datamunge_compute_GpuArgument dst, datamunge_compute_GpuArgument src,
                            size_t bytes) {
  if (!bytes) return DATAMUNGE_OK;
  const VulkanMemory* target = NULL;
  const VulkanMemory* source = NULL;
  DATAMUNGE_TRY(view(device, dst, &target));
  DATAMUNGE_TRY(view(device, src, &source));
  if (dst.offset % 4 || src.offset % 4 || bytes % 4)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Vulkan buffer copy offsets/length must be multiples of four bytes");
  if (target == source) {
    if (dst.offset == src.offset) return DATAMUNGE_OK;
    const size_t distance = dst.offset < src.offset ? src.offset - dst.offset : dst.offset - src.offset;
    if (bytes > distance)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "overlapping GPU copies require a temporary buffer");
  }
  return copy_range(device, target->buffer, source->buffer, (VkBufferCopy){src.offset, dst.offset, bytes});
}

/** @brief Fill a byte range natively, using staging for unaligned views. */
static datamunge_status fill(void* device, datamunge_compute_GpuArgument dst, uint8_t byte) {
  if (!dst.size) return DATAMUNGE_OK;
  const VulkanDevice* d = device;
  const VulkanMemory* target = NULL;
  DATAMUNGE_TRY(view(d, dst, &target));
  if (dst.offset % 4 || dst.size % 4)
    return write_range(d, target, dst.offset, NULL, byte, dst.size);
  DATAMUNGE_TRY(begin(d));
  vkCmdFillBuffer(d->command, target->buffer, dst.offset, dst.size, (uint32_t)byte * UINT32_C(0x01010101));
  return submit(d);
}

/** @brief Match the Vulkan context's existing lack of a packed native GEMM. */
static int supports_matmul(void* device) {
  (void)device;
  return 0;
}

/** @brief Return the fallback executor diagnostic for an unsupported native matrix product. */
static datamunge_status matmul(void* device, datamunge_compute_GpuArgument dst, datamunge_compute_GpuArgument a,
                              datamunge_compute_GpuArgument b, const datamunge_compute_MatrixProduct* product) {
  (void)device;
  (void)dst;
  (void)a;
  (void)b;
  (void)product;
  return datamunge_error(DATAMUNGE_LOGIC_ERROR, "native matrix adapter unavailable; enable CUDA and cuBLAS");
}

/** @brief Release every initialized pipeline object in dependency order. */
static void release_program(void* program) {
  VulkanProgram* p = program;
  if (p->pipeline) vkDestroyPipeline(p->device, p->pipeline, NULL);
  if (p->pool) vkDestroyDescriptorPool(p->device, p->pool, NULL);
  if (p->layout) vkDestroyPipelineLayout(p->device, p->layout, NULL);
  if (p->descriptors) vkDestroyDescriptorSetLayout(p->device, p->descriptors, NULL);
  if (p->shader) vkDestroyShaderModule(p->device, p->shader, NULL);
  datamunge_free(p);
}

/** @brief Validate the shader payload, work-group geometry and resource limits. */
static datamunge_status validate_program(const VulkanDevice* d, const datamunge_compute_KernelSource* source) {
  if (!source->spirv || source->spirv_words < 5 || source->spirv[0] != UINT32_C(0x07230203))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Vulkan program requires SPIR-V words");
  if (source->spirv_words > SIZE_MAX / sizeof(*source->spirv))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Vulkan SPIR-V size overflow");
  const VkPhysicalDeviceLimits* limits = &d->properties.limits;
  if (source->parameter_bytes % 4 || source->parameter_bytes > limits->maxPushConstantsSize ||
      source->buffers > limits->maxPerStageDescriptorStorageBuffers ||
      source->buffers > limits->maxDescriptorSetStorageBuffers)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Vulkan program layout exceeds device limits");
  uint64_t lanes = 1;
  for (size_t i = 0; i < 3; ++i) {
    if (source->local_size[i] > limits->maxComputeWorkGroupSize[i])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Vulkan local size exceeds device limits");
    lanes *= source->local_size[i];
  }
  if (lanes > limits->maxComputeWorkGroupInvocations)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Vulkan local invocation limit");
  return DATAMUNGE_OK;
}

/** @brief Compile the shader and pipeline, allocating descriptors when the program uses buffers. */
static datamunge_status make_pipeline(const datamunge_compute_KernelSource* source, const char* entry,
                                      VulkanProgram* p) {
  const VkDevice device = p->device;
  const VkShaderModuleCreateInfo shader = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = source->spirv_words * sizeof(*source->spirv), .pCode = source->spirv};
  DATAMUNGE_TRY(check(vkCreateShaderModule(device, &shader, NULL, &p->shader), "vkCreateShaderModule"));

  /* The common context validates this layout against a limit of 32 bindings. */
  VkDescriptorSetLayoutBinding bindings[32];
  for (uint32_t i = 0; i < source->buffers; ++i)
    bindings[i] = (VkDescriptorSetLayoutBinding){i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                                VK_SHADER_STAGE_COMPUTE_BIT, NULL};
  const VkDescriptorSetLayoutCreateInfo descriptors = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = source->buffers, .pBindings = source->buffers ? bindings : NULL};
  DATAMUNGE_TRY(check(vkCreateDescriptorSetLayout(device, &descriptors, NULL, &p->descriptors),
                      "vkCreateDescriptorSetLayout"));
  const VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, source->parameter_bytes};
  const VkPipelineLayoutCreateInfo layout = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &p->descriptors,
      .pushConstantRangeCount = source->parameter_bytes ? 1u : 0u,
      .pPushConstantRanges = source->parameter_bytes ? &range : NULL};
  DATAMUNGE_TRY(check(vkCreatePipelineLayout(device, &layout, NULL, &p->layout), "vkCreatePipelineLayout"));
  const VkComputePipelineCreateInfo pipeline = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = p->layout,
      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = p->shader, .pName = entry}};
  DATAMUNGE_TRY(check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline, NULL, &p->pipeline),
                      "vkCreateComputePipelines"));
  if (!source->buffers) return DATAMUNGE_OK;
  const VkDescriptorPoolSize size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, source->buffers};
  const VkDescriptorPoolCreateInfo pool = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1,
      .poolSizeCount = 1, .pPoolSizes = &size};
  DATAMUNGE_TRY(check(vkCreateDescriptorPool(device, &pool, NULL, &p->pool), "vkCreateDescriptorPool"));
  const VkDescriptorSetAllocateInfo allocation = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = p->pool,
      .descriptorSetCount = 1, .pSetLayouts = &p->descriptors};
  return check(vkAllocateDescriptorSets(device, &allocation, &p->set), "vkAllocateDescriptorSets");
}

/** @brief Compile a length-delimited SPIR-V program, releasing partial resources on failure. */
static datamunge_status program(void* device, const datamunge_compute_KernelSource* source, void** out) {
  const VulkanDevice* d = device;
  DATAMUNGE_TRY(validate_program(d, source));
  VulkanProgram* p = datamunge_calloc(1, sizeof(*p));
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating Vulkan program metadata");
  p->device = d->device;
  char* entry = NULL;
  datamunge_status status = datamunge_text_dup(datamunge_text_n(source->entry, source->entry_size), &entry);
  if (status == DATAMUNGE_OK) status = make_pipeline(source, entry, p);
  datamunge_free(entry);
  if (status == DATAMUNGE_OK) *out = p;
  else release_program(p);
  return status;
}

/** @brief Validate and update sequential storage bindings for this synchronous launch. */
static datamunge_status bind_arguments(const VulkanDevice* d, const VulkanProgram* p,
                                       const datamunge_compute_GpuArgument* buffers, size_t count) {
  VkDescriptorBufferInfo infos[32];
  VkWriteDescriptorSet writes[32];
  for (size_t i = 0; i < count; ++i) {
    const VulkanMemory* memory = NULL;
    DATAMUNGE_TRY(view(d, buffers[i], &memory));
    if (buffers[i].offset % d->properties.limits.minStorageBufferOffsetAlignment ||
        buffers[i].size > d->properties.limits.maxStorageBufferRange)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Vulkan storage view alignment/range exceeds device limits");
    infos[i] = (VkDescriptorBufferInfo){memory->buffer, buffers[i].offset, buffers[i].size};
    writes[i] = (VkWriteDescriptorSet){
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = p->set, .dstBinding = (uint32_t)i,
        .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &infos[i]};
  }
  if (count) vkUpdateDescriptorSets(d->device, (uint32_t)count, writes, 0, NULL);
  return DATAMUNGE_OK;
}

/** @brief Record the visibility barriers surrounding the compute dispatch. */
static void compute_barrier(VkCommandBuffer command, bool before) {
  const VkPipelineStageFlags outside = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT;
  const VkPipelineStageFlags inside = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  const VkMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = before ? VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT : VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = before ? VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
                              : VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_HOST_READ_BIT};
  vkCmdPipelineBarrier(command, before ? outside : inside, before ? inside : outside, 0,
                       1, &barrier, 0, NULL, 0, NULL);
}

/** @brief Launch a compiled shader and wait for its output to become available. */
static datamunge_status dispatch(void* device, void* program,
                                 const datamunge_compute_GpuArgument* buffers, size_t count,
                                 const void* parameters, size_t bytes, const uint32_t groups[3]) {
  const VulkanDevice* d = device;
  const VulkanProgram* p = program;
  if (!p || p->device != d->device)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "foreign Vulkan program");
  for (size_t i = 0; i < 3; ++i)
    if (groups[i] > d->properties.limits.maxComputeWorkGroupCount[i])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Vulkan dispatch dimensions exceed device limits");

  DATAMUNGE_TRY(bind_arguments(d, p, buffers, count));
  DATAMUNGE_TRY(begin(d));
  const VkCommandBuffer command = d->command;
  compute_barrier(command, true);
  vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipeline);
  if (p->set)
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1, &p->set, 0, NULL);
  if (bytes) vkCmdPushConstants(command, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)bytes, parameters);
  vkCmdDispatch(command, groups[0], groups[1], groups[2]);
  compute_barrier(command, false);
  return submit(d);
}

/** @brief Surface any pending device error after waiting for idle. */
static datamunge_status synchronize(void* device) {
  const VulkanDevice* d = device;
  return check(vkDeviceWaitIdle(d->device), "vkDeviceWaitIdle");
}

/** @brief Bind native Vulkan operations to the common C context. */
static const datamunge_compute_GpuOps vulkan_ops = {
    .release = release_device,
    .allocate = allocate,
    .release_allocation = release_allocation,
    .upload = upload,
    .download = download,
    .copy = copy,
    .fill = fill,
    .supports_matmul = supports_matmul,
    .matmul = matmul,
    .program = program,
    .release_program = release_program,
    .dispatch = dispatch,
    .synchronize = synchronize};

datamunge_status datamunge_compute_vulkan_context_create(uint32_t index, datamunge_compute_Context** out) {
  VulkanDevice* d = NULL;
  DATAMUNGE_TRY(create_device(index, &d));
  return datamunge_compute_Context_create_gpu((datamunge_compute_Device){DATAMUNGE_COMPUTE_VULKAN, index},
                                              &vulkan_ops, d, out);
}

#else
/** @brief Preserve the C++ diagnostic when Vulkan is disabled. */
static datamunge_status unavailable(void) {
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Vulkan backend was not enabled at build time");
}

datamunge_status datamunge_compute_vulkan_device_count(uint32_t* out) {
  (void)out;
  return unavailable();
}

datamunge_status datamunge_compute_vulkan_probe(uint32_t index, char name[256]) {
  (void)index;
  (void)name;
  return unavailable();
}

datamunge_status datamunge_compute_vulkan_context_create(uint32_t index, datamunge_compute_Context** out) {
  (void)index;
  (void)out;
  return unavailable();
}
#endif
