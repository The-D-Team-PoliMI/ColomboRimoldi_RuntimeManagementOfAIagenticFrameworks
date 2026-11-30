.PHONY: all build run clean

all: build

build:
	@cmake -B build > /dev/null
	@cmake --build build -j$$(nproc)

run: build
	@./build/data_agent_cpp $(ARGS)

clean:
	@rm -rf build