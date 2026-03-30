# Use NVIDIA PyTorch base (GPU ready)
FROM nvcr.io/nvidia/pytorch:26.03-py3

# Set working directory
WORKDIR /home/iiitn/Miheer-Project

# Copy dependency file
COPY requirements.txt .

# Install dependencies
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Copy your code
COPY . .

# Default command
CMD ["bash"]
