#pragma once

/// @file download.hpp
/// @brief Downloads and caches the datasets too large to compile into the library.
///
/// Files are stored under data_home() (one subdirectory per dataset) and downloaded at most
/// once: later calls find them on disk. Each download is checked against a pinned MD5 or SHA-256
/// checksum and moved into place only once complete, so an interrupted download never leaves
/// a corrupt file behind. Network downloads run the `curl` program, which must be on `PATH`;
/// `file://` sources (for example a local `DATAMUNGE_DATA_MIRROR`) are copied in-process and
/// need no external program.
///
/// Environment variables (the same ones the NN examples use, so caches are shared):
/// - `DATAMUNGE_DATA_DIR` -- the cache root (see data_home());
/// - `DATAMUNGE_DATA_OFFLINE=1` -- never download; a missing file throws instead;
/// - `DATAMUNGE_DATA_MIRROR` -- a base URL used instead of the original hosts, laid out as
///   `<mirror>/<dataset>/<file name>`; checksums still apply.
///
/// @code
/// const std::string csv = dm::datasets::fetch("diamonds");   // downloads once, ~2.7 MB
/// const std::string dir = dm::datasets::fetch("mnist");      // directory of IDX files
/// @endcode

#include <string>
#include <vector>

namespace datamunge::datasets {

/// @brief The cache root where downloaded datasets are stored.
///
/// The first of: `$DATAMUNGE_DATA_DIR`; `$XDG_CACHE_HOME/datamunge/datasets`;
/// `$HOME/.cache/datamunge/datasets`; on Windows `%LOCALAPPDATA%/datamunge/datasets`;
/// otherwise `build/datasets` relative to the working directory. Nothing is created.
///
/// @return The directory path (it may not exist yet).
///
/// @par Example
/// @code
/// std::print("{}\n", dm::datasets::data_home());   // e.g. /home/me/.cache/datamunge/datasets
/// @endcode
/// @see fetch()
std::string data_home();

/// @brief Sorted canonical names accepted by fetch(), including audited UCI tables.
///
/// UCI aliases are listed by datasets::uci_catalog().
/// @return An owned list of names, with no network or filesystem access.
///
/// @par Example
/// @code
/// for (const auto& name : dm::datasets::downloadable()) std::print("{}\n", name);
/// @endcode
std::vector<std::string> downloadable();

/// @brief Makes sure a downloadable dataset is on disk and returns where it is.
///
/// For tabular datasets this is the CSV file. UCI names such as "uci_53"
/// and "uci_iris" point to the same cache. UCI verifies size and SHA-256 on
/// every access and stages complete bytes before publishing them. For the
/// image datasets it is a directory: "mnist" and "fashion_mnist" hold the four uncompressed
/// IDX files (`train-images-idx3-ubyte`, ...); "cifar10" holds `data_batch_1..5.bin` and
/// `test_batch.bin`; "cifar100" holds `train.bin` and `test.bin` (the binary versions);
/// "sudoku" holds Norvig's `easy50.txt`, `top95.txt` and `hardest.txt`.
/// "karate_club" holds the970-byte original ZIP, GML topology and source README;
/// every cached archive/member is checksum-verified. karate_club() reads34nodes/78edges.
/// "rebot_devarm" holds 38 pinned Seeed DevArm CAD/URDF/STL files and the
/// CERN-OHL-W-2.0 source license in their upstream relative directory layout.
/// DevArm verifies the size and SHA-256 of every cached file on every call;
/// changed files throw without replacement. Missing files are staged and verified
/// before publication. It uses the same offline/mirror/cache controls, and works
/// without the optional native data-preparation dependencies. Hashing uses memory
/// proportional to the largest source file (about 35 MB).
/// Approximate download sizes: diamonds 2.7 MB, california_housing 1.4 MB, MNIST 11 MB,
/// Fashion-MNIST 30 MB, CIFAR-10 163 MB, CIFAR-100 161 MB, sudoku 14 KB, DevArm 56 MB.
///
/// @param name One of downloadable() or a registered UCI alias.
/// @param directory Where the files live; empty means `data_home() + "/" + name`. Files
///        already present there are used as they are, except UCI, DevArm and karate_club's verified files.
/// @return The local path of the CSV file or the dataset directory.
/// @throws std::invalid_argument for an unknown name.
/// @throws std::runtime_error if files are missing and downloading is disabled or fails, or
///         a download does not match its checksum.
///
/// @par Example
/// @code
/// const auto housing = dm::datasets::read_csv(dm::datasets::fetch("california_housing"));
/// @endcode
/// For a complete CAD asset tree, use `dm::datasets::fetch("rebot_devarm")`.
/// @par References
/// - Seeed reBot-DevArm source: https://github.com/Seeed-Projects/reBot-DevArm
/// @see data_home(), downloadable(), download_file(), karate_club()
std::string fetch(const std::string& name, const std::string& directory = "");

/// @brief Downloads @p url to @p destination, unless the destination already exists.
///
/// `file:///path` and `file://localhost/path` URLs (percent-decoded) are copied in-process;
/// other URLs are fetched with curl. Remote `file://host/...` URLs are rejected.
///
/// The file is downloaded into a temporary directory next to @p destination, checked, and only
/// then renamed into place. Parent directories are created as needed. `DATAMUNGE_DATA_OFFLINE`
/// is honored; `DATAMUNGE_DATA_MIRROR` is not (fetch() applies it).
///
/// @param url An `https://`, `http://` or `file://` URL.
/// @param destination The final file path.
/// @param md5 Expected lowercase hex MD5 of the downloaded bytes; empty skips the check.
/// @throws std::runtime_error if downloading is disabled or fails, or the checksum differs.
///
/// @par Example
/// @code
/// dm::datasets::download_file("https://example.org/data.csv", "/tmp/data.csv");
/// @endcode
void download_file(const std::string& url, const std::string& destination, const std::string& md5 = "");

} // namespace datamunge::datasets
