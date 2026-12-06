/** @file atari_frames.c
 *  @brief Native grayscale preprocessing and chronological frame storage. */
#include <datamunge/rl/environments/atari_frames.h>

datamunge_status datamunge_rl_atari_frame_geometry(int32_t width, int32_t height) {
  if (width < 1 || height < 1 || (int64_t)width * height > 16000000)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "positive bounded raw frame geometry required");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_atari_frame_max_pool(
    datamunge_vec_u8  current,
    datamunge_cvec_u8 previous) {
  return datamunge_rl_atari_frame_max_pool_impl(current, previous);
}

/** @brief Build increasing source box bounds, extending empty intervals to one pixel. */
static void box_bounds(int32_t size, int32_t* start, int32_t* stop) {
  enum { side = DATAMUNGE_RL_ATARI_FRAME_SIDE };
  int32_t lower = 0;
  for (int32_t i = 0; i < side; ++i) {
    const int32_t upper = (i + 1) * size / side;
    start[i]            = lower;
    stop[i]             = upper > lower ? upper : lower + 1;
    lower               = upper;
  }
}

/** @brief Compute the integer mean of one nonempty source box. */
static uint8_t
box_average(datamunge_cvec_u8 gray, int32_t width, int32_t x0, int32_t x1, int32_t y0, int32_t y1) {
  uint32_t      sum     = 0;
  const int32_t columns = x1 - x0;
  for (int32_t y = y0; y < y1; ++y) {
    const ptrdiff_t start = (ptrdiff_t)y * width + x0;
    const uint8_t*  row   = gray.data + start * gray.stride;
    for (int32_t x = 0; x < columns; ++x)
      sum += row[(ptrdiff_t)x * gray.stride];
  }
  // A whole valid source screen has at most 16 million bytes, so the sum fits UInt32.
  return (uint8_t)(sum / (uint32_t)(columns * (y1 - y0)));
}

datamunge_status datamunge_rl_atari_frame_resize(
    datamunge_cvec_u8 gray,
    int32_t           width,
    int32_t           height,
    datamunge_vec_u8  resized) {
  enum { side = DATAMUNGE_RL_ATARI_FRAME_SIDE };
  DATAMUNGE_TRY(datamunge_rl_atari_frame_geometry(width, height));
  if (gray.size != (size_t)width * (size_t)height || !gray.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "raw grayscale frame size mismatch");
  if (resized.size != DATAMUNGE_RL_ATARI_FRAME_PIXELS || !resized.data || !resized.stride)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid resized frame output");
  int32_t x0[side], x1[side], y0[side], y1[side];
  box_bounds(width, x0, x1);
  box_bounds(height, y0, y1);
  for (size_t y = 0; y < side; ++y)
    for (size_t x = 0; x < side; ++x)
      *datamunge_vec_u8_at(resized, y * side + x) =
          box_average(gray, width, x0[x], x1[x], y0[y], y1[y]);
  return DATAMUNGE_OK;
}

/** @brief Normalize one frame after view validation. */
static void normalize(datamunge_cvec_u8 pixels, datamunge_vec_f32 observation) {
  for (size_t i = 0; i < DATAMUNGE_RL_ATARI_FRAME_PIXELS; ++i)
    *datamunge_vec_f32_at(observation, i) = datamunge_cvec_u8_get(pixels, i) / 255.f;
}

datamunge_status datamunge_rl_atari_frame_normalize(
    datamunge_cvec_u8 pixels,
    datamunge_vec_f32 observation) {
  if (pixels.size != DATAMUNGE_RL_ATARI_FRAME_PIXELS || !pixels.data ||
      observation.size != pixels.size || !observation.data || !observation.stride)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid frame normalization views");
  normalize(pixels, observation);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_AtariFrameStack_init(
    datamunge_rl_AtariFrameStack* stack,
    int32_t                       width,
    int32_t                       height) {
  if (!stack)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing frame stack");
  DATAMUNGE_TRY(datamunge_rl_atari_frame_geometry(width, height));
  stack->width  = width;
  stack->height = height;
  datamunge_rl_AtariFrameStack_clear(stack);
  return DATAMUNGE_OK;
}

void datamunge_rl_AtariFrameStack_clear(datamunge_rl_AtariFrameStack* stack) {
  if (stack) {
    stack->count = 0;
    stack->next  = 0;
  }
}

datamunge_status datamunge_rl_AtariFrameStack_push(
    datamunge_rl_AtariFrameStack* stack,
    datamunge_cvec_u8             gray) {
  if (!stack)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing frame stack");
  const size_t slot = stack->next;
  DATAMUNGE_TRY(datamunge_rl_atari_frame_resize(
      gray,
      stack->width,
      stack->height,
      datamunge_vec_u8_of(stack->pixels[slot], DATAMUNGE_RL_ATARI_FRAME_PIXELS)));
  stack->next = (slot + 1) % DATAMUNGE_RL_ATARI_STACK_SIZE;
  if (stack->count < DATAMUNGE_RL_ATARI_STACK_SIZE)
    ++stack->count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_AtariFrameStack_last(
    const datamunge_rl_AtariFrameStack* stack,
    datamunge_cvec_u8*                  pixels) {
  if (!stack || !pixels)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing frame stack or view");
  if (!stack->count)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "no preprocessed frame");
  const size_t slot =
      (stack->next + DATAMUNGE_RL_ATARI_STACK_SIZE - 1) % DATAMUNGE_RL_ATARI_STACK_SIZE;
  *pixels = datamunge_cvec_u8_of(stack->pixels[slot], DATAMUNGE_RL_ATARI_FRAME_PIXELS);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_AtariFrameStack_observe(
    const datamunge_rl_AtariFrameStack* stack,
    datamunge_vec_f32                   observation) {
  enum { pixels = DATAMUNGE_RL_ATARI_FRAME_PIXELS, frames = DATAMUNGE_RL_ATARI_STACK_SIZE };
  if (!stack)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing frame stack");
  if (stack->count != frames)
    return datamunge_error(
        DATAMUNGE_LOGIC_ERROR, "four frames required before reading observation");
  if (observation.size != frames * pixels || !observation.data || !observation.stride)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid stacked observation output");
  for (size_t i = 0; i < frames; ++i) {
    const size_t            slot  = (stack->next + i) % frames;
    const datamunge_vec_f32 slice = {
        datamunge_vec_f32_at(observation, i * pixels), pixels, observation.stride};
    normalize(datamunge_cvec_u8_of(stack->pixels[slot], pixels), slice);
  }
  return DATAMUNGE_OK;
}
