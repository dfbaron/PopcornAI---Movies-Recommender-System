# PopcornAI Recommender API Documentation

## Overview

REST API for movie recommendations using content-based and collaborative filtering. Built with FastAPI.

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Ensure Models Are Trained

```bash
# If not already done
python main_data_pipeline.py
python main_training.py
```

### 3. Run the API Server

```bash
# Development server
python api/app.py

# Or with uvicorn
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Access API Documentation

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **OpenAPI JSON**: http://localhost:8000/openapi.json

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=api --cov-report=html

# Run specific test file
pytest tests/test_api.py -v

# Run specific test class
pytest tests/test_api.py::TestCollaborativeRecommendations -v
```

## API Endpoints

### General Endpoints

#### GET `/` - Root
Welcome message and API information.

**Response:**
```json
{
  "message": "Welcome to PopcornAI Recommender API",
  "version": "1.0.0",
  "docs": "/docs",
  "health": "/health"
}
```

#### GET `/health` - Health Check
Check API health and model loading status.

**Response:**
```json
{
  "status": "healthy",
  "models_loaded": {
    "content_based": true,
    "collaborative": true
  },
  "version": "1.0.0"
}
```

### Recommendation Endpoints

#### POST `/recommendations/collaborative` - Personalized Recommendations

Get personalized movie recommendations for an existing user using collaborative filtering.

**Request Body:**
```json
{
  "user_id": 1,
  "n": 10,
  "filter_seen": true,
  "min_rating": 4.0
}
```

**Parameters:**
- `user_id` (int, required): User ID from training data
- `n` (int, optional): Number of recommendations (default: 10, max: 100)
- `filter_seen` (bool, optional): Filter out already-rated movies (default: true)
- `min_rating` (float, optional): Minimum predicted rating threshold (0.5-5.0)

**Response:**
```json
{
  "user_id": 1,
  "recommendations": [
    {
      "movie_id": 260,
      "score": 4.8,
      "title": "Star Wars (1977)"
    },
    {
      "movie_id": 1196,
      "score": 4.7,
      "title": "The Empire Strikes Back (1980)"
    }
  ],
  "total_recommendations": 2
}
```

**Example cURL:**
```bash
curl -X POST "http://localhost:8000/recommendations/collaborative" \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "n": 10, "filter_seen": true}'
```

**Example Python:**
```python
import requests

response = requests.post(
    "http://localhost:8000/recommendations/collaborative",
    json={
        "user_id": 1,
        "n": 10,
        "filter_seen": True,
        "min_rating": 4.0
    }
)

recommendations = response.json()
print(f"Got {len(recommendations['recommendations'])} recommendations")
```

---

#### POST `/recommendations/content-based` - Similar Movies

Get similar movies to a given movie using content-based filtering.

**Request Body:**
```json
{
  "movie_id": 1,
  "n": 10,
  "min_similarity": 0.5
}
```

**Parameters:**
- `movie_id` (int, required): Query movie ID
- `n` (int, optional): Number of similar movies (default: 10, max: 100)
- `min_similarity` (float, optional): Minimum similarity threshold (0.0-1.0)

**Response:**
```json
{
  "query_movie_id": 1,
  "query_movie_title": "Toy Story (1995)",
  "recommendations": [
    {
      "movie_id": 3114,
      "score": 0.95,
      "title": "Toy Story 2 (1999)"
    },
    {
      "movie_id": 78499,
      "score": 0.88,
      "title": "Toy Story 3 (2010)"
    }
  ],
  "total_recommendations": 2
}
```

**Example cURL:**
```bash
curl -X POST "http://localhost:8000/recommendations/content-based" \
  -H "Content-Type: application/json" \
  -d '{"movie_id": 1, "n": 5}'
```

**Example Python:**
```python
import requests

response = requests.post(
    "http://localhost:8000/recommendations/content-based",
    json={
        "movie_id": 1,
        "n": 10,
        "min_similarity": 0.7
    }
)

similar_movies = response.json()
```

---

#### POST `/recommendations/new-user` - Cold-Start Recommendations

Get recommendations for a new user based on their initial ratings (cold-start scenario).

**Request Body:**
```json
{
  "rated_movies": {
    "1": 5.0,
    "260": 4.5,
    "1196": 4.0
  },
  "n": 10,
  "strategy": "content_based"
}
```

**Parameters:**
- `rated_movies` (dict, required): Dictionary of {movie_id: rating} pairs
  - Ratings must be between 0.5 and 5.0
  - At least one rated movie required
- `n` (int, optional): Number of recommendations (default: 10, max: 100)
- `strategy` (string, optional): Recommendation strategy
  - `"content_based"`: Find similar movies to highly-rated ones (default)
  - `"popular"`: Recommend popular movies
  - `"hybrid"`: Combine content-based and popular

**Response:**
```json
{
  "recommendations": [
    {
      "movie_id": 3114,
      "score": 0.92,
      "title": "Toy Story 2 (1999)"
    },
    {
      "movie_id": 589,
      "score": 0.85,
      "title": "Terminator 2: Judgment Day (1991)"
    }
  ],
  "total_recommendations": 2,
  "strategy_used": "content_based",
  "input_movies_count": 3
}
```

**Example cURL:**
```bash
curl -X POST "http://localhost:8000/recommendations/new-user" \
  -H "Content-Type: application/json" \
  -d '{"rated_movies": {"1": 5.0, "260": 4.5}, "n": 5, "strategy": "content_based"}'
```

**Example Python:**
```python
import requests

# New user's initial ratings
rated_movies = {
    1: 5.0,      # Toy Story - loved it
    260: 4.5,    # Star Wars - really liked
    1196: 4.0    # Empire Strikes Back - liked
}

response = requests.post(
    "http://localhost:8000/recommendations/new-user",
    json={
        "rated_movies": rated_movies,
        "n": 10,
        "strategy": "content_based"
    }
)

recommendations = response.json()
print(f"Strategy used: {recommendations['strategy_used']}")
print(f"Got {len(recommendations['recommendations'])} recommendations")
```

---

#### POST `/recommendations/batch` - Batch Recommendations

Get recommendations for multiple users in a single request (batch processing).

**Request Body:**
```json
{
  "user_ids": [1, 2, 3],
  "n": 5,
  "filter_seen": true
}
```

**Parameters:**
- `user_ids` (list, required): List of user IDs (min: 1, max: 100)
- `n` (int, optional): Number of recommendations per user (default: 10, max: 50)
- `filter_seen` (bool, optional): Filter out seen movies (default: true)

**Response:**
```json
{
  "recommendations": {
    "1": [
      {"movie_id": 260, "score": 4.8, "title": "Star Wars (1977)"}
    ],
    "2": [
      {"movie_id": 1, "score": 4.9, "title": "Toy Story (1995)"}
    ],
    "3": [
      {"movie_id": 589, "score": 4.5, "title": "Terminator 2 (1991)"}
    ]
  },
  "total_users": 3,
  "recommendations_per_user": 5
}
```

**Example cURL:**
```bash
curl -X POST "http://localhost:8000/recommendations/batch" \
  -H "Content-Type: application/json" \
  -d '{"user_ids": [1, 2, 3], "n": 5}'
```

**Example Python:**
```python
import requests

response = requests.post(
    "http://localhost:8000/recommendations/batch",
    json={
        "user_ids": [1, 2, 3, 4, 5],
        "n": 10,
        "filter_seen": True
    }
)

batch_recs = response.json()

for user_id, recommendations in batch_recs['recommendations'].items():
    print(f"User {user_id}: {len(recommendations)} recommendations")
```

## Error Responses

All endpoints return consistent error responses:

**404 Not Found:**
```json
{
  "detail": "User not found in training data",
  "error_code": "USER_NOT_FOUND"
}
```

**422 Validation Error:**
```json
{
  "detail": [
    {
      "loc": ["body", "user_id"],
      "msg": "ensure this value is greater than 0",
      "type": "value_error.number.not_gt"
    }
  ]
}
```

**500 Internal Server Error:**
```json
{
  "detail": "Internal server error",
  "error_code": "INTERNAL_ERROR"
}
```

**503 Service Unavailable:**
```json
{
  "detail": "Recommendation engine not initialized"
}
```

## Use Cases

### Use Case 1: Personalized Dashboard

Get personalized recommendations for a logged-in user's dashboard.

```python
import requests

def get_user_dashboard_recommendations(user_id, n=20):
    """Get recommendations for user dashboard."""
    response = requests.post(
        "http://localhost:8000/recommendations/collaborative",
        json={
            "user_id": user_id,
            "n": n,
            "filter_seen": True,
            "min_rating": 4.0  # Only highly-rated predictions
        }
    )

    if response.status_code == 200:
        return response.json()['recommendations']
    else:
        print(f"Error: {response.json()}")
        return []

# Usage
recommendations = get_user_dashboard_recommendations(user_id=42, n=20)
for rec in recommendations[:5]:
    print(f"{rec['title']}: {rec['score']:.2f}")
```

### Use Case 2: Similar Movies Widget

Show similar movies on a movie detail page.

```python
import requests

def get_similar_movies_widget(movie_id, n=6):
    """Get similar movies for 'You might also like' widget."""
    response = requests.post(
        "http://localhost:8000/recommendations/content-based",
        json={
            "movie_id": movie_id,
            "n": n,
            "min_similarity": 0.6
        }
    )

    if response.status_code == 200:
        data = response.json()
        return {
            "current_movie": data['query_movie_title'],
            "similar_movies": data['recommendations']
        }
    return None

# Usage
widget_data = get_similar_movies_widget(movie_id=1)  # Toy Story
print(f"Similar to {widget_data['current_movie']}:")
for movie in widget_data['similar_movies']:
    print(f"  - {movie['title']} (similarity: {movie['score']:.2f})")
```

### Use Case 3: New User Onboarding

Get recommendations for a new user after they rate a few movies.

```python
import requests

def onboard_new_user(initial_ratings):
    """Get recommendations for new user during onboarding."""
    response = requests.post(
        "http://localhost:8000/recommendations/new-user",
        json={
            "rated_movies": initial_ratings,
            "n": 15,
            "strategy": "hybrid"  # Best for new users
        }
    )

    if response.status_code == 200:
        return response.json()
    return None

# Usage - User rates 3 movies during onboarding
initial_ratings = {
    "1": 5.0,      # Loved Toy Story
    "260": 4.5,    # Really liked Star Wars
    "296": 3.5     # Liked Pulp Fiction
}

result = onboard_new_user(initial_ratings)
print(f"Welcome! Based on your {result['input_movies_count']} ratings,")
print(f"here are {len(result['recommendations'])} movies you might enjoy:")
for rec in result['recommendations'][:5]:
    print(f"  - {rec['title']}")
```

### Use Case 4: Email Recommendations

Generate batch recommendations for email campaigns.

```python
import requests

def generate_email_recommendations(user_ids, n_per_user=10):
    """Generate recommendations for email campaign."""
    response = requests.post(
        "http://localhost:8000/recommendations/batch",
        json={
            "user_ids": user_ids,
            "n": n_per_user,
            "filter_seen": True
        }
    )

    if response.status_code == 200:
        return response.json()['recommendations']
    return {}

# Usage - Generate for 1000 users
user_ids = list(range(1, 1001))
batch_size = 100

all_recommendations = {}
for i in range(0, len(user_ids), batch_size):
    batch = user_ids[i:i+batch_size]
    batch_recs = generate_email_recommendations(batch, n_per_user=5)
    all_recommendations.update(batch_recs)

print(f"Generated recommendations for {len(all_recommendations)} users")
```

## Performance Considerations

- **Collaborative filtering**: ~10-20ms per request
- **Content-based**: ~1-5ms per request (with precomputed similarities)
- **Batch requests**: Use for >10 users to reduce overhead
- **Caching**: Consider adding Redis cache for frequent requests
- **Rate limiting**: Implement for production deployment

## Deployment

### Docker Deployment

Create `Dockerfile`:

```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run:

```bash
docker build -t popcornai-api .
docker run -p 8000:8000 -v $(pwd)/models:/app/models popcornai-api
```

### Production Settings

```python
# For production, update CORS settings in api/app.py
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://yourdomain.com"],  # Specific origins
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
```

## Troubleshooting

### Models Not Loading

**Error:** `503 Service Unavailable - Recommendation engine not initialized`

**Solution:**
1. Ensure models are trained: `python main_training.py`
2. Check models directory exists: `ls models/`
3. Verify model files: `ls models/content_based/` and `ls models/collaborative/`

### User Not Found

**Error:** `404 Not Found - User not found in training data`

**Solution:** Use `/recommendations/new-user` endpoint for users not in training data.

### Movie Not Found

**Error:** `404 Not Found - Movie ID not found`

**Solution:** Verify movie ID exists in the MovieLens 25M dataset.

## API Versioning

Current version: `1.0.0`

Future versions will be available at `/v2/`, `/v3/`, etc.

## Rate Limiting

Recommended rate limits for production:
- General endpoints: 100 requests/minute
- Batch endpoints: 10 requests/minute
- Health check: 1000 requests/minute

## Support

For issues or questions:
- GitHub Issues: [Your GitHub Repo]
- Documentation: http://localhost:8000/docs
- API Reference: http://localhost:8000/redoc
