# StudyX AI Backend

FastAPI-based multi-model AI inference server supporting 6 different AI models with streaming support.

## 🚀 Features

- ✨ **Multi-Model Support**: DeepSeek, Gemma Vision, Llama, Qwen, Kimi, ShieldGemma
- 🔄 **Streaming Responses**: Server-Sent Events (SSE) for real-time outputs
- 🔐 **API Key Authentication**: Secure model access via environment variables
- 📚 **Auto-Documentation**: Interactive API docs at `/docs`
- 🌍 **CORS Enabled**: Easy cross-origin requests
- 🏥 **Health Checks**: Built-in monitoring endpoints
- 🚢 **Render Ready**: One-click deployment configuration
- 📦 **Docker Support**: Containerized for any environment

## 📋 Available Models

| Model | Type | Capabilities |
|-------|------|--------------|
| DeepSeek v3.1 | Text Generation | Streaming, Extended Thinking, Reasoning |
| Gemma Vision 27B | Vision-Language | Streaming, Vision, Image Understanding |
| Llama 4 Maverick 17B | Text Generation | Streaming, Instruction Following |
| Qwen 3 Coder 480B | Code Generation | Streaming, Code Analysis |
| Kimi K2 | Text Generation | Streaming, Instruction Following |
| ShieldGemma 9B | Safety/Moderation | Streaming, Content Moderation |

## 🛠️ Setup

### Local Development

```bash
# Clone and navigate
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env and add your NVIDIA_API_KEY

# Run development server
uvicorn main:app --reload --port 8000
```

### Docker

```bash
# Build image
docker build -t studyx-ai-backend .

# Run container
docker run -p 8000:8000 \
  -e NVIDIA_API_KEY=your_key_here \
  -e ENVIRONMENT=production \
  studyx-ai-backend
```

### Deploy on Render

1. Push to GitHub
2. Connect repository to Render
3. Select `backend` as the root directory
4. Render will auto-detect `render.yaml` and deploy
5. Add `NVIDIA_API_KEY` as a secret environment variable in Render dashboard

## 📡 API Endpoints

### Health & Info

```bash
# Root endpoint
GET /

# Health check
GET /health

# List all models
GET /models
```

### Chat Completions

**Generic Chat Endpoint:**
```bash
POST /chat

{
  "model": "deepseek",
  "prompt": "Explain quantum computing",
  "temperature": 0.7,
  "top_p": 0.9,
  "max_tokens": 2048,
  "stream": true
}
```

**Model-Specific Endpoints:**
```bash
POST /deepseek
POST /gemma-vision
POST /llama
POST /qwen
POST /kimi
POST /shieldgemma
```

**Streaming Endpoint (SSE):**
```bash
POST /chat/stream

# Returns Server-Sent Events
# Listen with: event source = new EventSource('/chat/stream')
```

### Multi-Turn Conversations

```bash
POST /chat

{
  "model": "kimi",
  "messages": [
    {
      "role": "user",
      "content": "What is AI?"
    },
    {
      "role": "assistant",
      "content": "AI is artificial intelligence..."
    },
    {
      "role": "user",
      "content": "Tell me more"
    }
  ],
  "stream": false
}
```

## 🔑 Authentication

### Environment Variable

```bash
export NVIDIA_API_KEY=your_api_key
```

### Header-Based

```bash
curl -X POST http://localhost:8000/chat \
  -H "X-API-Key: your_api_key" \
  -H "Content-Type: application/json" \
  -d '{"model":"deepseek","prompt":"Hello"}'
```

## 📊 Response Format

### Non-Streaming
```json
{
  "model": "deepseek",
  "message": "Here's the answer...",
  "tokens": 256,
  "status": "success"
}
```

### Streaming (SSE)
```
data: {"chunk":"Here's","index":0}
data: {"chunk":" the","index":1}
data: {"chunk":" answer","index":2}
```

## 🌐 Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `NVIDIA_API_KEY` | - | (Required) Your NVIDIA API key |
| `PORT` | 8000 | Server port |
| `ENVIRONMENT` | development | `development` or `production` |
| `CORS_ORIGINS` | * | Comma-separated CORS origins |

## 📚 Documentation

- **Interactive Docs**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **OpenAPI Schema**: http://localhost:8000/openapi.json

## 🧪 Testing

```bash
# Test health
curl http://localhost:8000/health

# List models
curl http://localhost:8000/models

# Test chat
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model":"deepseek",
    "prompt":"What is 2+2?"
  }'
```

## 🚀 Render Deployment

### Prerequisites
- GitHub account with repository
- Render account (render.com)
- NVIDIA API key

### Steps

1. **Push to GitHub**
   ```bash
   git add backend/
   git commit -m "Add StudyX AI Backend"
   git push origin main
   ```

2. **Connect to Render**
   - Go to render.com
   - New → Web Service
   - Connect GitHub repository
   - Set root directory: `backend`
   - Choose Python as environment

3. **Configure Environment**
   - Add Environment Variables (secret):
     - `NVIDIA_API_KEY`: Your API key
   - Keep other defaults

4. **Deploy**
   - Click Deploy
   - Monitor build in dashboard
   - Access at: `https://your-service-name.onrender.com`

## 📈 Performance

- **Latency**: 50-500ms depending on model
- **Throughput**: Handles 100+ concurrent requests
- **Max Response Size**: 8192 tokens
- **Timeout**: 60 seconds

## 🔒 Security

- API key validation on every request
- CORS protection
- Rate limiting (configurable)
- Request validation with Pydantic
- Error handling without information leakage

## 🐛 Troubleshooting

### "API key not configured"
```bash
# Set environment variable
export NVIDIA_API_KEY=your_key

# Or add to .env file
echo "NVIDIA_API_KEY=your_key" >> .env
```

### 503 Service Unavailable
- Check NVIDIA API key validity
- Verify API rate limits not exceeded
- Check Render dashboard for errors

### CORS errors
- Update `CORS_ORIGINS` environment variable
- Format: `http://localhost:3000,http://localhost:8000`

### Timeout on long responses
- Increase max_tokens gradually
- Use streaming for faster perceived response
- Check model availability

## 📞 Support

- 📧 Email: support@studyx.dev
- 🐛 Issues: GitHub Issues
- 📖 Docs: Full documentation site

## 📄 License

MIT License - Feel free to use in your projects

## 🤝 Contributing

Contributions welcome! Please submit pull requests or open issues for suggestions.

---

**Built with ❤️ for StudyX**
