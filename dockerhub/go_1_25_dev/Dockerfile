# Use the official Go 1.25 image based on Debian Buster
FROM golang:1.25

# Set environment variables for Go (Optional but useful for some tools)
ENV GOPATH=/go
ENV GOROOT=/usr/local/go
ENV PATH=$GOROOT/bin:$GOPATH/bin:$PATH

# Install dependencies and utilities (git, curl, vim, etc.)
RUN apt-get update && apt-get install -y \
    git \
    curl \
    vim \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create a working directory in the container
WORKDIR /workspace

# Add Go module files (go.mod and go.sum) to Docker image
COPY go.mod go.sum ./

# Download Go dependencies (libraries)
RUN go mod download

# Copy the rest of your Go project to the container
COPY . .

# Expose port for remote debugging or application if needed (optional)
EXPOSE 8080

# Set up volume mount for Go code (you will mount this when you run the container)
VOLUME /workspace

# The default command could be a shell (bash or sh) or you can start Go-based services
CMD ["/bin/bash"]
