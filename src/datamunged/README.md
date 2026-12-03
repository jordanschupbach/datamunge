# datamunged

D bindings (SWIG) to the [datamunge](https://github.com/jordanschupbach/datamunge) C++ library.

```d
import datamunge;
import std.stdio : writeln;

void main() {
    auto p = new Polynomial([-1.0, 0.0, 1.0]);
    writeln(p.to_tex("h")); // {h}^{2} - 1
}
```

`dub add datamunged`: before building, the package compiles its wrapper library
`lib/libdatamunge_wrap` (C++23) against the installed datamunge library, found through
`pkg-config datamunge`, and programs get an rpath to it. With `DATAMUNGE_USE_SYSTEM_LIB=0` and
`DATAMUNGE_SOURCE_DIR` set to a datamunge checkout, the library is built from source and linked into
the wrapper instead.
