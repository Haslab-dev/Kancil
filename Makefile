CXX = clang++
CXXFLAGS = -std=c++17 -O3 -arch arm64 -fobjc-arc -Wall -Wextra -Wno-unused-parameter -Isrc
LDFLAGS = -framework Foundation -framework Metal

TARGET = engine
SRCS = src/main.mm src/tokenizer.cpp

.PHONY: all clean bench test

all: $(TARGET)

$(TARGET): $(SRCS) src/config.h src/server.h src/tokenizer.h
	$(CXX) $(CXXFLAGS) $(SRCS) -o $(TARGET) $(LDFLAGS)

bench: $(TARGET)
	./$(TARGET) --bench-gemv

clean:
	rm -f $(TARGET)
