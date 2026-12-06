/** @file atari_frames.h
 *  @brief Grayscale box filtering, flicker pooling and four-frame Atari observations. */
#ifndef DATAMUNGE_RL_ENVIRONMENTS_ATARI_FRAMES_H
#define DATAMUNGE_RL_ENVIRONMENTS_ATARI_FRAMES_H

#include <datamunge/base/status.h>
#include <datamunge/base/view.h>

DATAMUNGE_C_BEGIN

/** @brief Side length of a resized square frame. */
#define DATAMUNGE_RL_ATARI_FRAME_SIDE 84
/** @brief Number of pixels in one resized frame. */
#define DATAMUNGE_RL_ATARI_FRAME_PIXELS \
  (DATAMUNGE_RL_ATARI_FRAME_SIDE * DATAMUNGE_RL_ATARI_FRAME_SIDE)
/** @brief Number of consecutive resized frames needed for an observation. */
#define DATAMUNGE_RL_ATARI_STACK_SIZE 4

/** @brief Self-contained ring of resized grayscale frames.
 *  Initialize before reading or pushing. Ordinary C struct assignment copies the history.
 *  The stack owns its frame bytes. Serialize calls that access the same mutable stack.
 *  @par Example
 *  See datamunge_rl_AtariFrameStack_init().
 */
typedef struct datamunge_rl_AtariFrameStack {
  int32_t width;  /**< Configured source width. */
  int32_t height; /**< Configured source height. */
  size_t  count;  /**< Number of valid frames. */
  size_t  next;   /**< Index of the next ring slot to replace. */
  uint8_t pixels[DATAMUNGE_RL_ATARI_STACK_SIZE]
                [DATAMUNGE_RL_ATARI_FRAME_PIXELS]; /**< Frame storage. */
} datamunge_rl_AtariFrameStack;

/** @brief Validate source width and height without allocating any frame storage.
 *  @param width Positive width in pixels.
 *  @param height Positive height in pixels, with width times height at most 16 million.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  See datamunge_rl_AtariFrameStack_init().
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_atari_frame_geometry(int32_t width, int32_t height);

/** @brief Max-pool the current grayscale bytes with the previous screen to reduce flicker.
 *  @param current Writable pixels, distinct addresses for each element.
 *  @param previous Same-sized view or empty to skip pooling. Views may be identical or disjoint.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. On error current is unchanged.
 *  @par Example
 *  @code{.c}
 *  uint8_t current[] = {1, 4};
 *  const uint8_t previous[] = {3, 2};
 *  datamunge_rl_atari_frame_max_pool(datamunge_vec_u8_of(current, 2),
 *                                  datamunge_cvec_u8_of(previous, 2));
 *  // current = {3, 4}
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_atari_frame_max_pool(datamunge_vec_u8 current, datamunge_cvec_u8 previous);

/** @brief Resize one grayscale screen by truncating the integer mean of each source box.
 *  Upsampling chooses the source cell at the lower edge of the output box.
 *  @param gray Source rows in order, with width times height bytes.
 *  @param width Positive source width.
 *  @param height Positive source height, with width times height at most 16 million.
 *  @param resized Writable view of 84 by 84 bytes, disjoint from gray.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. On error resized is unchanged.
 *  @par Example
 *  See datamunge_rl_AtariFrameStack_push().
 *  @par References
 *  Mnih et al. (2015), Human-level control through deep reinforcement learning.
 *  doi:10.1038/nature14236. This implementation uses integer box filtering.
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_atari_frame_resize(
    datamunge_cvec_u8 gray,
    int32_t           width,
    int32_t           height,
    datamunge_vec_u8  resized);

/** @brief Copy one resized frame to Float32, dividing each byte by 255.f.
 *  @param pixels One resized frame of 84 by 84 bytes.
 *  @param observation Writable view of the same length, disjoint from pixels.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. On error observation is unchanged.
 *  @par Example
 *  See datamunge_rl_AtariFrameStack_observe().
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_atari_frame_normalize(datamunge_cvec_u8 pixels, datamunge_vec_f32 observation);

/** @brief Initialize or reset a stack to an empty history with the given source dimensions.
 *  @param stack Writable stack.
 *  @param width Positive source width.
 *  @param height Positive source height, with width times height at most 16 million.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. On error stack is unchanged.
 *  @par Example
 *  @code{.c}
 *  datamunge_rl_AtariFrameStack stack;
 *  datamunge_rl_AtariFrameStack_init(&stack, 2, 2);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_AtariFrameStack_init(
    datamunge_rl_AtariFrameStack* stack,
    int32_t                       width,
    int32_t                       height);

/** @brief Discard the history of an initialized stack and retain its dimensions.
 *  @param stack Initialized stack, or NULL to do nothing.
 *  @par Example
 *  See datamunge_rl_AtariFrameStack_init().
 */
DATAMUNGE_C_API void datamunge_rl_AtariFrameStack_clear(datamunge_rl_AtariFrameStack* stack);

/** @brief Resize and append a screen, evicting the oldest frame once the stack is full.
 *  @param stack Initialized stack.
 *  @param gray Borrowed raw grayscale pixels, disjoint from the stack.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. On error the history is unchanged.
 *  @par Example
 *  @code{.c}
 *  datamunge_rl_AtariFrameStack stack;
 *  const uint8_t screen[] = {0, 64, 128, 255};
 *  datamunge_rl_AtariFrameStack_init(&stack, 2, 2);
 *  datamunge_rl_AtariFrameStack_push(&stack, datamunge_cvec_u8_of(screen, 4));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_AtariFrameStack_push(datamunge_rl_AtariFrameStack* stack, datamunge_cvec_u8 gray);

/** @brief Borrow the last resized frame.
 *  @param stack Initialized stack.
 *  @param pixels Receives a view valid until its ring slot is overwritten or the stack is cleared,
 *                reinitialized or destroyed.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_LOGIC_ERROR if empty.
 *          On error pixels is unchanged.
 *  @par Example
 *  See datamunge_rl_AtariFrameStack_push().
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_AtariFrameStack_last(
    const datamunge_rl_AtariFrameStack* stack,
    datamunge_cvec_u8*                  pixels);

/** @brief Copy a complete four-frame stack to Float32 in oldest-first order.
 *  @param stack Initialized stack.
 *  @param observation Writable view of 28,224 coordinates, disjoint from the stack.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_LOGIC_ERROR if incomplete.
 *          On error observation is unchanged.
 *  @par Example
 *  @code{.c}
 *  datamunge_rl_AtariFrameStack stack;
 *  const uint8_t screen = 255;
 *  float observation[DATAMUNGE_RL_ATARI_STACK_SIZE * DATAMUNGE_RL_ATARI_FRAME_PIXELS];
 *  datamunge_rl_AtariFrameStack_init(&stack, 1, 1);
 *  for (int i = 0; i < 4; ++i)
 *    datamunge_rl_AtariFrameStack_push(&stack, datamunge_cvec_u8_of(&screen, 1));
 *  datamunge_rl_AtariFrameStack_observe(&stack, datamunge_vec_f32_of(observation, 28224));
 *  // observation[0] = 1.f
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_AtariFrameStack_observe(
    const datamunge_rl_AtariFrameStack* stack,
    datamunge_vec_f32                   observation);

/** @brief Shared C pooling kernel, inline for contiguous C++ readers. */
DATAMUNGE_C_INLINE datamunge_status
datamunge_rl_atari_frame_max_pool_impl(datamunge_vec_u8 current, datamunge_cvec_u8 previous) {
  if (!previous.size)
    return DATAMUNGE_OK;
  if (current.size != previous.size || !current.data || !previous.data ||
      (current.size > 1 && !current.stride))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "max-pool frame geometry mismatch");
  for (size_t i = 0; i < current.size; ++i) {
    uint8_t*      current_pixel  = datamunge_vec_u8_at(current, i);
    const uint8_t previous_pixel = datamunge_cvec_u8_get(previous, i);
    *current_pixel = *current_pixel < previous_pixel ? previous_pixel : *current_pixel;
  }
  return DATAMUNGE_OK;
}

DATAMUNGE_C_END
#endif
