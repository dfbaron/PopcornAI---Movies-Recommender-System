# PopcornAI API Quick Start Guide

## Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Ensure Models Are Ready
```bash
# Check if models exist
ls models/content_based/
ls models/collaborative/

# If not, train them first
python main_data_pipeline.py  # ~1-2 hours
python main_training.py        # ~1 hour
```

## Running the API

### Development Server
```bash
# Option 1: Direct Python
python api/app.py

# Option 2: Uvicorn with auto-reload
uvicorn api.app:app --reload --host 0.0.0.0 --port 8000
```

### Access Documentation
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
- Health Check: http://localhost:8000/health

## Testing

### Run All Tests
```bash
pytest tests/ -v
```

### Run with Coverage
```bash
pytest tests/ --cov=api --cov-report=html
# View coverage: open htmlcov/index.html
```

### Run Specific Tests
```bash
# Test specific file
pytest tests/test_api.py -v

# Test specific class
pytest tests/test_api.py::TestCollaborativeRecommendations -v

# Test specific function
pytest tests/test_api.py::TestCollaborativeRecommendations::test_get_recommendations_success -v
```

### Run Tests by Marker
```bash
pytest -m api       # Only API tests
pytest -m utils     # Only utility tests
pytest -m unit      # Only unit tests
```

## Quick API Examples

### 1. Get Personalized Recommendations
```bash
curl -X POST "http://localhost:8000/recommendations/collaborative" \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": 1,
    "n": 10,
    "filter_seen": true,
    "min_rating": 4.0
  }'
```

### 2. Get Similar Movies
```bash
curl -X POST "http://localhost:8000/recommendations/content-based" \
  -H "Content-Type: application/json" \
  -d '{
    "movie_id": 1,
    "n": 5,
    "min_similarity": 0.7
  }'
```

### 3. New User Recommendations
```bash
curl -X POST "http://localhost:8000/recommendations/new-user" \
  -H "Content-Type: application/json" \
  -d '{
    "rated_movies": {"1": 5.0, "260": 4.5, "1196": 4.0},
    "n": 10,
    "strategy": "content_based"
  }'
```

### 4. Batch Recommendations
```bash
curl -X POST "http://localhost:8000/recommendations/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "user_ids": [1, 2, 3],
    "n": 5,
    "filter_seen": true
  }'
```

## Python Client Examples

### Setup
```python
import requests

API_BASE_URL = "http://localhost:8000"
```

### Example 1: Get Recommendations for User
```python
response = requests.post(
    f"{API_BASE_URL}/recommendations/collaborative",
    json={
        "user_id": 1,
        "n": 10,
        "filter_seen": True
    }
)

if response.status_code == 200:
    data = response.json()
    print(f"Got {data['total_recommendations']} recommendations")
    for rec in data['recommendations']:
        print(f"  {rec['title']}: {rec['score']:.2f}")
else:
    print(f"Error: {response.json()}")
```

### Example 2: Get Similar Movies
```python
response = requests.post(
    f"{API_BASE_URL}/recommendations/content-based",
    json={
        "movie_id": 1,  # Toy Story
        "n": 5
    }
)

if response.status_code == 200:
    data = response.json()
    print(f"Movies similar to {data['query_movie_title']}:")
    for rec in data['recommendations']:
        print(f"  {rec['title']} (similarity: {rec['score']:.2f})")
```

### Example 3: New User Cold-Start
```python
# New user rates a few movies
rated_movies = {
    1: 5.0,      # Toy Story - loved it
    260: 4.5,    # Star Wars - really liked
    1196: 4.0    # Empire Strikes Back - liked
}

response = requests.post(
    f"{API_BASE_URL}/recommendations/new-user",
    json={
        "rated_movies": rated_movies,
        "n": 10,
        "strategy": "hybrid"
    }
)

if response.status_code == 200:
    data = response.json()
    print(f"Strategy: {data['strategy_used']}")
    print(f"Recommendations based on {data['input_movies_count']} ratings:")
    for rec in data['recommendations']:
        print(f"  {rec['title']}")
```

## Common Issues

### Issue: 503 Service Unavailable
**Solution:** Models not loaded. Train models first:
```bash
python main_training.py
```

### Issue: 404 User Not Found
**Solution:** User not in training data. Use `/recommendations/new-user` endpoint.

### Issue: Tests Failing
**Solution:** Install test dependencies:
```bash
pip install pytest pytest-asyncio httpx
```

## Performance Tips

1. **Batch Requests**: Use `/recommendations/batch` for multiple users
2. **Caching**: Consider Redis for frequently accessed users
3. **Min Rating Filter**: Use to reduce response size
4. **Precomputed Similarities**: Already enabled in content-based model

## Next Steps

1. ✅ API is running
2. ✅ Tests are passing
3. 📝 Read [API_DOCUMENTATION.md](API_DOCUMENTATION.md) for full reference
4. 🚀 Deploy to production (see Docker section in documentation)
5. 🔒 Add authentication/authorization
6. 📊 Add monitoring and logging
7. ⚡ Add rate limiting

## Test Coverage Summary

Run to see coverage:
```bash
pytest tests/ --cov=api --cov-report=term-missing
```

Expected coverage: >90%

## Support

- API Docs: http://localhost:8000/docs
- Full Documentation: [API_DOCUMENTATION.md](API_DOCUMENTATION.md)
- Implementation Guide: [README_IMPLEMENTATION.md](README_IMPLEMENTATION.md)
