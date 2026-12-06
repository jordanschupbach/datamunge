.PHONY: all build

TARGET ?= dynarray_example_c

all: build

build:
	cmake -S all -B build -DCMAKE_INSTALL_PREFIX=/usr/
	make -C build -j10

test:
	./build/tests/run_tests
clean:
	rm -rf build

run: build
	./build/examples/${TARGET}

memcheck: build
	valgrind ./build/examples/${TARGET}

install:
	sudo make cmake -C build install

python:
	rm -rf ./build ./dist
	python -m pip install -e .


CLING_COMPILE_FLAGS:="-std=c++23"
CLING_LINK_FLAGS += $(shell pkg-config --cflags --libs datamunge_cpp)


repl:
	cling ${CLING_INCLUDE_FLAGS} ${CLING_COMPILE_FLAGS} ${CLING_LINK_FLAGS}



