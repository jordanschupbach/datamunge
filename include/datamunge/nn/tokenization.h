/** @file tokenization.h
 *  @brief UTF-8 splitting, reference BPE and WordPiece, and padded token batches. C++: tokenization.hpp. */
#ifndef DATAMUNGE_NN_TOKENIZATION_H
#define DATAMUNGE_NN_TOKENIZATION_H

#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Receive one borrowed token.
 *  @param context User state.
 *  @param token Size-delimited bytes, valid until the visitor returns.
 *  @return DATAMUNGE_OK or an error that stops the operation. */
typedef datamunge_status (*datamunge_nn_TokenVisitor)(void* context, datamunge_text token);

/** @brief Split valid UTF-8 into scalar strings or ASCII-whitespace words.
 *  @param text Borrowed input.
 *  @param words True to emit nonempty words, false to emit one token per scalar.
 *  @param visitor Token callback. Invalid input may follow earlier callbacks in scalar mode.
 *  @param context User state.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or a callback error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_tokenize_text(datamunge_text_of("one two"), true, token_visitor, context);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_tokenize_text(
    datamunge_text text, bool words, datamunge_nn_TokenVisitor visitor, void* context);

/** @brief A single weighted whole word for BPE training. */
typedef struct datamunge_nn_WeightedWord {
  datamunge_text word; /**< Nonempty UTF-8 word with no ASCII whitespace. */
  uint64_t count;      /**< Positive corpus frequency. */
} datamunge_nn_WeightedWord;

/** @brief One learned adjacent-pair merge. */
typedef struct datamunge_nn_BpePair {
  datamunge_text left;  /**< First token. */
  datamunge_text right; /**< Second token. */
} datamunge_nn_BpePair;

/** @brief Immutable encoder with an owned scalar alphabet and ranked merge rules.
 *  Concurrent readers may share the model while its owner keeps it alive.
 *  @see datamunge_nn_Bpe_train() */
typedef struct datamunge_nn_Bpe datamunge_nn_Bpe;

/** @brief Learn nonoverlapping BPE merges with weighted counts and lexicographic ties.
 *  @param corpus Borrowed weighted single words.
 *  @param count Number of entries, positive. Repeated words contribute separately.
 *  @param max_merges Maximum number of merges, possibly zero.
 *  @param min_count Positive minimum weighted pair count.
 *  @param out Receives the owned model.
 *  @return DATAMUNGE_OK or an argument, size or allocation error.
 *  @par Example
 *  @code{.c}
 *  const datamunge_nn_WeightedWord corpus[] = {{datamunge_text_of("aaa"), 3}};
 *  datamunge_nn_Bpe* model = NULL;
 *  datamunge_nn_Bpe_train(corpus, 1, 1, 2, &model);
 *  datamunge_nn_Bpe_free(model);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_Bpe_train(
    const datamunge_nn_WeightedWord* corpus, size_t count, size_t max_merges,
    uint64_t min_count, datamunge_nn_Bpe** out);

/** @brief Apply the ranked merge list to one UTF-8 word.
 *  @param model Trained model, or NULL for an empty alphabet and merge list.
 *  @param word Borrowed UTF-8 word. An empty word emits no tokens.
 *  @param visitor Receives tokens after all validation and merging.
 *  @param context User state.
 *  @return DATAMUNGE_OK or an argument, size, allocation or callback error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_Bpe_encode_word(model, datamunge_text_of("aa"), token_visitor, context);
 *  @endcode
 *  @see datamunge_nn_Bpe_train() */
DATAMUNGE_C_API datamunge_status datamunge_nn_Bpe_encode_word(
    const datamunge_nn_Bpe* model, datamunge_text word, datamunge_nn_TokenVisitor visitor, void* context);

/** @brief Save the alphabet and ranked merges as locale-independent TFLOW_BPE_V1 quoted text.
 *  @param model Trained model, or NULL for an empty alphabet and merge list.
 *  @param out Receives owned bytes, released with datamunge_free().
 *  @param size Receives the byte count, excluding the final NUL.
 *  @return DATAMUNGE_OK or an argument, size or allocation error.
 *  @par Example
 *  @code{.c}
 *  char* text = NULL;
 *  size_t size = 0;
 *  datamunge_nn_Bpe_save(model, &text, &size);
 *  datamunge_free(text);
 *  @endcode
 *  @see datamunge_nn_Bpe_load() */
DATAMUNGE_C_API datamunge_status datamunge_nn_Bpe_save(const datamunge_nn_Bpe* model, char** out, size_t* size);

/** @brief Restore a model, checking alphabet scalars, duplicate symbols and merge dependencies.
 *  @param text Borrowed TFLOW_BPE_V1 text.
 *  @param out Receives the owned model on success.
 *  @return DATAMUNGE_OK or an argument, size or allocation error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_Bpe* copy = NULL;
 *  datamunge_nn_Bpe_load(datamunge_text_of("TFLOW_BPE_V1 1 0\na\n"), &copy);
 *  datamunge_nn_Bpe_free(copy);
 *  @endcode
 *  @see datamunge_nn_Bpe_save() */
DATAMUNGE_C_API datamunge_status datamunge_nn_Bpe_load(datamunge_text text, datamunge_nn_Bpe** out);

/** @brief Borrow the merge rules in application order.
 *  @param model Model, or NULL for an empty merge list.
 *  @param count Optional destination for the number of rules.
 *  @return Array valid until the model is freed.
 *  @par Example
 *  @code{.c}
 *  size_t count = 0;
 *  const datamunge_nn_BpePair* rules = datamunge_nn_Bpe_merges(model, &count);
 *  @endcode */
DATAMUNGE_C_API const datamunge_nn_BpePair* datamunge_nn_Bpe_merges(const datamunge_nn_Bpe* model, size_t* count);

/** @brief Release a model returned by train or load.
 *  @param model Owned model, or NULL.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_Bpe_free(model);
 *  model = NULL;
 *  @endcode */
DATAMUNGE_C_API void datamunge_nn_Bpe_free(datamunge_nn_Bpe* model);

/** @brief Immutable greedy WordPiece encoder with an owned vocabulary.
 *  Concurrent readers may share the model while its owner keeps it alive.
 *  @see datamunge_nn_WordPiece_create() */
typedef struct datamunge_nn_WordPiece datamunge_nn_WordPiece;

/** @brief Validate and compile a stable caller-ordered WordPiece vocabulary.
 *  @param vocabulary Borrowed unique nonempty UTF-8 tokens with PAD=0 and UNK=1 first.
 *  @param count Number of vocabulary pieces.
 *  @param max_chars Positive maximum Unicode scalar count per word.
 *  @param out Receives the owned encoder.
 *  @return DATAMUNGE_OK or an argument, size or allocation error.
 *  @par Example
 *  @code{.c}
 *  const datamunge_text vocabulary[] = {datamunge_text_of("[PAD]"), datamunge_text_of("[UNK]"), datamunge_text_of("a")};
 *  datamunge_nn_WordPiece* model = NULL;
 *  datamunge_nn_WordPiece_create(vocabulary, 3, 100, &model);
 *  datamunge_nn_WordPiece_free(model);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_WordPiece_create(
    const datamunge_text* vocabulary, size_t count, size_t max_chars, datamunge_nn_WordPiece** out);

/** @brief Receive one encoded vocabulary ID.
 *  @param context User state.
 *  @param id Stable zero-based ID.
 *  @return DATAMUNGE_OK or an error to stop encoding. */
typedef datamunge_status (*datamunge_nn_TokenIdVisitor)(void* context, int32_t id);

/** @brief Greedily encode a word or ASCII-whitespace sentence.
 *  The longest matching pieces win. A failed suffix or exceeded length
 *  replaces the entire word by UNK.
 *  @param model Immutable encoder.
 *  @param text Borrowed UTF-8 input.
 *  @param sentence True to split input on ASCII whitespace.
 *  @param visitor Receives IDs in order.
 *  @param context User state.
 *  @return DATAMUNGE_OK or an argument, size, allocation or callback error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_WordPiece_encode(pieces, datamunge_text_of("a a"), true, id_visitor, context);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_WordPiece_encode(
    const datamunge_nn_WordPiece* model, datamunge_text text, bool sentence,
    datamunge_nn_TokenIdVisitor visitor, void* context);

/** @brief Borrow the caller-ordered vocabulary.
 *  @param model Encoder.
 *  @param count Optional destination for the number of pieces.
 *  @return Tokens valid until the model is freed.
 *  @par Example
 *  @code{.c}
 *  size_t count = 0;
 *  const datamunge_text* vocab = datamunge_nn_WordPiece_vocabulary(pieces, &count);
 *  @endcode */
DATAMUNGE_C_API const datamunge_text* datamunge_nn_WordPiece_vocabulary(
    const datamunge_nn_WordPiece* model, size_t* count);

/** @brief Release a WordPiece encoder.
 *  @param model Owned encoder, or NULL.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_WordPiece_free(pieces);
 *  pieces = NULL;
 *  @endcode */
DATAMUNGE_C_API void datamunge_nn_WordPiece_free(datamunge_nn_WordPiece* model);

/** @brief Borrowed packed sequence of signed token IDs. */
typedef struct datamunge_nn_TokenSequence {
  const int32_t* ids; /**< May be NULL for an empty sequence. */
  size_t count;      /**< Number of IDs before truncation. */
} datamunge_nn_TokenSequence;

/** @brief Fill packed Int32 IDs and Float32 masks after right truncation and zero padding.
 *  @param sequences Borrowed input rows.
 *  @param count Positive number of rows.
 *  @param max_length Positive output width.
 *  @param ids Writable output with count times max_length Int32 elements.
 *  @param mask Disjoint writable output with the same number of Float32 elements.
 *  On failure either output may have been partially written.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_LENGTH_ERROR.
 *  @par Example
 *  @code{.c}
 *  const int32_t input[] = {2, 3};
 *  const datamunge_nn_TokenSequence row = {input, 2};
 *  int32_t ids[3];
 *  float mask[3];
 *  datamunge_nn_pad_tokens(&row, 1, 3, ids, mask);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_pad_tokens(
    const datamunge_nn_TokenSequence* sequences, size_t count, size_t max_length, int32_t* ids, float* mask);

DATAMUNGE_C_END
#endif
