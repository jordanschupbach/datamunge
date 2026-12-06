/** @file zlib_codec_impl.h
 *  @brief RFC 1951 tables shared by bounded-buffer and streaming DEFLATE. */
#ifndef DATAMUNGE_IMAGE_ZLIB_CODEC_IMPL_H
#define DATAMUNGE_IMAGE_ZLIB_CODEC_IMPL_H

/** @brief Base match length for each RFC 1951 length code. */
static const int datamunge_deflate_length_base[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                       31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
/** @brief Extra bits appended to each match length code. */
static const int datamunge_deflate_length_extra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                        2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
/** @brief Base backward distance for each distance code. */
static const int datamunge_deflate_distance_base[30] = {1,   2,   3,   4,   5,   7,    9,    13,   17,   25,   33,   49,   65,    97,    129,
                                     193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
/** @brief Extra bits appended to each distance code. */
static const int datamunge_deflate_distance_extra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6,
                                      6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
/** @brief Order of the code-length alphabet in a dynamic header. */
static const int datamunge_deflate_code_length_order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

#endif
