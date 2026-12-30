# Compiler and flags
CXX := /usr/bin/g++
CXXFLAGS := -std=c++17 -lboost_program_options -lboost_filesystem -lboost_system
LDFLAGS := -lboost_program_options -lboost_filesystem -lboost_system

# Include directories
INCLUDES := -I. \
            -I./cost-model/include \
            -I./cost-model/include/base \
            -I./cost-model/include/tools \
            -I./cost-model/include/user-api \
            -I./cost-model/include/dataflow-analysis \
            -I./cost-model/include/dataflow-specification-language \
            -I./cost-model/include/design-space-exploration \
            -I./cost-model/include/cost-analysis \
            -I./cost-model/include/abstract-hardware-model \
            -I./cost-model/src

# Source files
SRCS := maestro-top.cpp \
        cost-model/src/BASE_base-objects.cpp

# Object files
OBJS := $(SRCS:.cpp=.o)

# Target executable
TARGET := maestro

# Default target
all: $(TARGET)

# Rule to build the executable
$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -o $(TARGET) $(OBJS) $(LDFLAGS)

# Rule to compile .cpp files to .o files
%.o: %.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

# Clean up
clean:
	rm -f $(OBJS) $(TARGET)

# Print current directory and file to compile
print:
	@echo "Current directory: $(CURDIR)"
	@echo "File to compile: cost-model/src/BASE_base-objects.cpp"

.PHONY: all clean print

