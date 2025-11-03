# Project Name

## Description
A brief description of AI Cheat Detection Model goes here. This project is built using Python and FastAPI with Swagger documentation.

## Prerequisites
- Python 3.11
- pip (Python package installer)
- Docker (optional, for containerized deployment)

## Installation

### Local Installation
1. Clone the repository:
```bash
git clone
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Docker Installation
1. Build the Docker image:
```bash
docker build -t interview-integrity .
```

2. Run the container:
```bash
docker run -p 8000:8000 interview-integrity
```

## Usage
The application provides a RESTful API with Swagger documentation. After starting the application:

1. Access the Swagger UI documentation at: `http://localhost:8000/docs`
2. Access the ReDoc documentation at: `http://localhost:8000/redoc`

The API includes the following endpoints:
- `GET /`: Welcome message
- `GET /items/`: List all items
- `GET /items/{item_id}`: Get a specific item
- `POST /items/`: Create a new item


