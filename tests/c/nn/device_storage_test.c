/** @file device_storage_test.c
 *  @brief Test tensor allocation and native storage submissions through the C API. */
#include <datamunge/nn/device_storage.h>

#include "../../../src/datamunge/compute/gpu.h"
#include "../check.h"
#include <stdlib.h>

typedef struct MockGpu {
  unsigned launches;
} MockGpu;

static void release_device(void* device) { (void)device; }

static datamunge_status allocate(void* device, size_t bytes, void** out) {
  (void)device;
  *out = calloc(bytes ? bytes : 1, 1);
  return *out ? DATAMUNGE_OK : DATAMUNGE_NO_MEMORY;
}

static datamunge_status upload(
    void* device, datamunge_compute_GpuArgument destination, const void* source, size_t size) {
  (void)device;
  memcpy((unsigned char*)destination.allocation + destination.offset, source, size);
  return DATAMUNGE_OK;
}

static datamunge_status download(
    void* device, void* destination, datamunge_compute_GpuArgument source, size_t size) {
  (void)device;
  memcpy(destination, (const unsigned char*)source.allocation + source.offset, size);
  return DATAMUNGE_OK;
}

static datamunge_status program(void* device, const datamunge_compute_KernelSource* source, void** out) {
  CHECK(source->entry_size == 4 && strcmp(source->entry, "main") == 0);
  CHECK(source->spirv_words > 5 && source->spirv[0] == 0x07230203);
  CHECK(source->ptx_size > 0 && strstr(source->ptx, ".visible .entry main") != NULL);
  CHECK(source->parameter_bytes == 32 && source->buffers == 3 && source->local_size[0] == 64);
  *out = device;
  return DATAMUNGE_OK;
}

static datamunge_status dispatch(
    void* device, void* program_handle, const datamunge_compute_GpuArgument* buffers, size_t count,
    const void* parameters, size_t bytes, const uint32_t groups[3]) {
  MockGpu* mock = device;
  ++mock->launches;
  CHECK(program_handle == device && count == 3 && bytes == 32);
  if (count != 3 || bytes != 32)
    return DATAMUNGE_INVALID_ARGUMENT;
  uint32_t args[8];
  memcpy(args, parameters, sizeof args);
  CHECK(groups[0] == 1 && groups[1] == 1 && groups[2] == 1);
  CHECK(buffers[1].size >= args[0] && args[7] == 0);
  unsigned char* output = (unsigned char*)buffers[1].allocation + buffers[1].offset;
  if (args[4] == 1) {
    const unsigned char* pattern = (const unsigned char*)&args[5];
    for (uint32_t i = 0; i < args[0]; ++i)
      output[i] = pattern[i % args[1]];
  } else {
    const unsigned char* input = (const unsigned char*)buffers[0].allocation + buffers[0].offset;
    const unsigned char* layout = (const unsigned char*)buffers[2].allocation + buffers[2].offset;
    for (uint32_t i = 0; i < args[0] / args[1]; ++i) {
      uint32_t index = i, source = args[3];
      for (uint32_t axis = args[2]; axis-- > 0;) {
        uint32_t pair[2];
        memcpy(pair, layout + 8 * axis, sizeof pair);
        source += (index % pair[0]) * pair[1];
        index /= pair[0];
      }
      memcpy(output + i * args[1], input + source * args[1], args[1]);
    }
  }
  return DATAMUNGE_OK;
}

static const datamunge_compute_GpuOps mock_ops = {
    .release = release_device,
    .allocate = allocate,
    .release_allocation = free,
    .upload = upload,
    .download = download,
    .program = program,
    .release_program = release_device,
    .dispatch = dispatch,
};

int main(void) {
  datamunge_compute_Context* cpu = NULL;
  datamunge_compute_Buffer input = {0}, output = {0};
  CHECK_OK(datamunge_compute_Context_create((datamunge_compute_Device){DATAMUNGE_COMPUTE_CPU, 0}, 1, &cpu));
  CHECK_OK(datamunge_nn_storage_allocate(cpu, 5, &input));
  CHECK(input.size == 5);
  datamunge_compute_Context_release(cpu);
  uint8_t* host = NULL;
  CHECK_OK(datamunge_compute_Buffer_host_data(input, &host));
  CHECK(host != NULL);
  datamunge_compute_Buffer_release(&input);

  MockGpu mock = {0};
  datamunge_compute_Context* gpu = NULL;
  CHECK_OK(datamunge_compute_Context_create_gpu(
      (datamunge_compute_Device){DATAMUNGE_COMPUTE_VULKAN, 0}, &mock_ops, &mock, &gpu));
  CHECK_OK(datamunge_nn_storage_allocate(gpu, 5, &input));
  CHECK_OK(datamunge_nn_storage_allocate(gpu, 3, &output));
  CHECK(input.size == 8 && output.size == 4);
  CHECK(datamunge_compute_Context_live_bytes(gpu) == 12);
  CHECK_STATUS(datamunge_nn_storage_allocate(gpu, UINT32_MAX - 2, &output), DATAMUNGE_LENGTH_ERROR);
  CHECK(output.size == 4);
  const uint8_t original[] = {9, 12, 6, 3, 5};
  CHECK_OK(datamunge_compute_upload(gpu, input, original, sizeof original));
  datamunge_compute_Context* other = NULL;
  datamunge_compute_Buffer transited = {0}, received = {0};
  CHECK_OK(datamunge_compute_Context_create((datamunge_compute_Device){DATAMUNGE_COMPUTE_CPU, 0}, 1, &cpu));
  CHECK_OK(datamunge_compute_Context_create_gpu(
      (datamunge_compute_Device){DATAMUNGE_COMPUTE_CUDA, 0}, &mock_ops, &mock, &other));
  CHECK_OK(datamunge_nn_storage_allocate(other, 3, &transited));
  CHECK_OK(datamunge_nn_storage_allocate(cpu, 3, &received));
  CHECK_OK(datamunge_nn_storage_transfer(gpu, input, 1, other, transited, 3));
  CHECK_OK(datamunge_nn_storage_transfer(other, transited, 0, cpu, received, 3));
  CHECK_OK(datamunge_compute_Buffer_host_data(received, &host));
  CHECK(memcmp(host, original + 1, 3) == 0);
  CHECK_OK(datamunge_nn_storage_transfer(cpu, received, 1, gpu, output, 2));
  uint8_t roundtrip[2];
  CHECK_OK(datamunge_compute_download(gpu, roundtrip, output, sizeof roundtrip));
  CHECK(memcmp(roundtrip, original + 2, sizeof roundtrip) == 0);
  CHECK_STATUS(datamunge_nn_storage_transfer(cpu, received, 2, gpu, output, 2), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STATUS(datamunge_nn_storage_transfer(gpu, input, 0, cpu, received, 4), DATAMUNGE_OUT_OF_RANGE);
  datamunge_compute_Buffer_release(&transited);
  datamunge_compute_Buffer_release(&received);
  datamunge_compute_Context_release(other);
  datamunge_compute_Context_release(cpu);
  datamunge_compute_Program* shader = NULL;
  CHECK_OK(datamunge_nn_storage_program(gpu, &shader));
  uint8_t result[8];
  const int64_t shape[] = {3}, stride[] = {-2};
  CHECK_OK(datamunge_nn_storage_pack(gpu, shader, input, output, 3, 1, 1, shape, stride, 4));
  CHECK_OK(datamunge_compute_download(gpu, result, output, 3));
  CHECK(result[0] == 5 && result[1] == 6 && result[2] == 9);
  CHECK(datamunge_compute_Context_live_bytes(gpu) == 12);
  CHECK_STATUS(datamunge_nn_storage_pack(gpu, shader, input, output, 3, 1, 1, shape, stride, 3),
               DATAMUNGE_OUT_OF_RANGE);
  CHECK_STATUS(datamunge_nn_storage_pack(gpu, shader, input, input, 3, 1, 1, shape, stride, 4),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_nn_storage_pack(gpu, shader, input, output, 0, 1, 0, NULL, NULL, 0));
  CHECK(mock.launches == 1);

  const uint8_t pattern[] = {0x13, 0x89, 0x56, 0xDF, 0x11, 0x6C, 0x8A, 0xFF};
  CHECK_OK(datamunge_nn_storage_fill(gpu, shader, input, 8, pattern, 8));
  CHECK_OK(datamunge_compute_download(gpu, result, input, 8));
  CHECK(memcmp(pattern, result, sizeof result) == 0);

  int64_t dims[20], strides[20];
  for (size_t i = 0; i < 20; ++i) {
    dims[i] = 1;
    strides[i] = INT64_MIN;
  }
  dims[19] = 3;
  strides[19] = 0;
  CHECK_OK(datamunge_nn_storage_pack(gpu, shader, input, output, 3, 1, 20, dims, strides, 1));
  CHECK_OK(datamunge_compute_download(gpu, result, output, 3));
  CHECK(result[0] == 0x89 && result[1] == 0x89 && result[2] == 0x89);
  CHECK(datamunge_compute_Context_live_bytes(gpu) == 12);

  datamunge_compute_Buffer_release(&output);
  datamunge_compute_Buffer_release(&input);
  CHECK(datamunge_compute_Context_live_bytes(gpu) == 0);
  datamunge_compute_Program_release(shader);
  datamunge_compute_Context_release(gpu);
  return check_finish();
}
