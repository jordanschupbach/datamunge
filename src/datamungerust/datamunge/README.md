# datamunge (Rust)

Rust bindings to the [datamunge](https://github.com/jordanschupbach/datamunge) C++ library, generated
by Rosetta.

```toml
[dependencies]
datamunge = "0.1"                      # links the installed core (pkg-config datamunge)
# datamunge = { git = "https://github.com/jordanschupbach/datamunge", features = ["bundled"] }
```

```rust
use datamunge::*;

fn main() -> Result<()> {
    let p = Polynomial::new_coeffs(&[-1.0, 0.0, 1.0])?;
    println!("{}", p.to_tex_with_variable("h")?); // {h}^{2} - 1
    Ok(())
}
```

The crate compiles its generated C ABI wrapper with the system C++ compiler (C++23). By default it
links the installed datamunge core, found through `pkg-config datamunge`; the program then loads
`libdatamunge` like any shared library (a standard library directory, `LD_LIBRARY_PATH`, or an
rpath such as `RUSTFLAGS="-C link-arg=-Wl,-rpath,$(pkg-config --variable=libdir datamunge)"`).
The `bundled` feature (or `DATAMUNGE_USE_SYSTEM_LIB=0`) instead builds the core from source with
CMake and links it statically; it needs the datamunge sources, so use a git or path dependency or
set `DATAMUNGE_SOURCE_DIR` to a checkout.
