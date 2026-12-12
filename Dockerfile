# Use an official lightweight Python image.
FROM python:3.13-slim

# Set the working directory inside the container.
WORKDIR /app

# Copy and install dependencies (gunicorn is listed in requirements.txt).
COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code (see .dockerignore).
COPY . .

# Expose the port the app runs on.
EXPOSE 5000

# One BLAS thread per worker keeps a small instance responsive.
ENV OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1

# Run the Flask application with gunicorn.
CMD ["gunicorn", "--workers", "3", "--timeout", "120", "--bind", "0.0.0.0:5000", "sims:app"]
