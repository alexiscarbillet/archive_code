# Use an official Node.js runtime as the base image
FROM node:22

# Set the working directory inside the container
WORKDIR /app

# Install essential tools
RUN apt-get update && apt-get install -y \
    curl \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install PostgreSQL client (if needed for DB interaction)
RUN apt-get update && apt-get install -y postgresql-client

# Install frontend libraries
RUN npm install -g create-react-app

# Copy package.json and package-lock.json to the container
COPY package*.json ./

# Install Node.js dependencies
RUN npm install

# Copy the app's source code to the container
COPY . .

# Expose the app's port (frontend and backend)
EXPOSE 3000

# Set the command to run the application
CMD ["npm", "start"]
