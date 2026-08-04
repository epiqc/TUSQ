# Compiler and flags
CC = g++
NVCC = nvcc
CUQUANTUM_ROOT = /opt/saturncloud/envs/saturn
INCLUDES = -I../include -I$(CUQUANTUM_ROOT)/include
LIBS = -L$(CUQUANTUM_ROOT)/lib -lcustatevec
INCLUDE_FILES = $(wildcard include/*.hpp)
CFLAGS = -std=c++20 $(INCLUDES) $(LIBS)

# Target executable
TARGET = example_qaoa 
# Source files (Ensure qasm_parser.cpp is included)
SRC = example_qaoa.cpp ../src/qasm/qasm_parser.cpp ../src/utils.cu ../src/helper.cpp

# Source files
# SRC = test_qasm_parser.cpp

# Build rule
all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(SRC) $(INCLUDES) $(LIBS) -o $(TARGET)

# Clean rule
clean:
	rm -f $(TARGET)
