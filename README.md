# Hugging Face Chatbot with Streamlit

A full-featured, multi-language chatbot application using Streamlit, integrated with Hugging Face Inference API for generative AI tasks (text, image, and audio generation).

## Features

- 💬 **Chat with AI** - Interactive chatbot powered by LLMs
- 🎨 **Image Generation** - Generate images from text descriptions
- 🔊 **Speech Synthesis** - Convert text to speech
- 🎨 **Modern UI** - Clean and intuitive Streamlit interface
- 🌓 **Theme Support** - Dark and light theme options
- ⚙️ **Model Selection** - Choose from multiple AI models
- 🔐 **Secure** - API key stored in environment variables

## Project Setup

### Prerequisites

- Python 3.8+
- Hugging Face account with API access
- HF_TOKEN (Hugging Face API key)

### Phase 1: Environment Configuration

1. **Create Virtual Environment**
   ```bash
   python -m venv .venv
   ```

2. **Activate Virtual Environment**
   
   On Windows:
   ```bash
   .venv\Scripts\activate
   ```
   
   On macOS/Linux:
   ```bash
   source .venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   
   Or install individually:
   ```bash
   pip install streamlit huggingface_hub python-dotenv
   ```

4. **Create .env File**
   
   Create a `.env` file in the project root and add your Hugging Face API token:
   ```
   HF_TOKEN=your_huggingface_api_token_here
   ```

### Phase 2: Running the Application

Start the Streamlit app:
```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

## Usage

### Chat Mode
- Select "Chat" from the sidebar
- Choose your preferred AI model
- Type your message and press Enter
- The AI will generate and display a response

### Image Generation
- Select "Image Generation" from the sidebar
- Choose an image generation model
- Describe the image you want to generate
- Click "Generate" button
- The generated image will be displayed

### Speech Synthesis
- Select "Speech Synthesis" from the sidebar
- Choose a speech model
- Enter text you want converted to speech
- Click "Generate Speech" button
- The audio will be playable in the app

## File Structure

```
ChatBOT_HF/
├── app.py                 # Main Streamlit application
├── .env                   # Environment variables (API keys)
├── .gitignore            # Git ignore rules
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Configuration

### Available Models

**Chat Models:**
- `meta-llama/Llama-2-70b-chat-hf`
- `openai/gpt-oss-120b:groq`
- `mistralai/Mistral-7B-Instruct-v0.1`

**Image Generation:**
- `stabilityai/stable-diffusion-xl-base-1.0`
- `runwayml/stable-diffusion-v1-5`

**Speech Synthesis:**
- `espnet/kan-bayashi_ljspeech_glow-tts`

## Hugging Face Integration

The application uses the Hugging Face Inference API through the `InferenceClient` class. The API key is loaded from the `.env` file via the `python-dotenv` library.

### Core Functions

- `generate_text_hf()` - Generate text responses
- `generate_image_hf()` - Generate images from text
- `generate_audio_hf()` - Convert text to speech

## Notes

- API calls to Hugging Face Inference API may have rate limits
- Some models require specific API tier access
- Longer text generation may take time depending on model and API load
- Image generation quality depends on the selected model

## Troubleshooting

**HF_TOKEN not found error:**
- Ensure the `.env` file exists in the project root
- Verify your HF_TOKEN is correctly set in the `.env` file

**Connection errors:**
- Check your internet connection
- Verify your API token is valid
- Ensure you have sufficient HF credits

**Model not available:**
- Some models may require specific API access
- Try switching to a different model
- Check Hugging Face documentation for model availability

## Future Enhancements

- [ ] Chat history persistence
- [ ] Custom model fine-tuning interface
- [ ] Multi-language support
- [ ] Conversational memory/context window
- [ ] File upload support
- [ ] Export chat history
- [ ] Cost tracking and analytics

## License

This project is open source and available under the MIT License.

## Support

For issues and questions:
1. Check the [Hugging Face Documentation](https://huggingface.co/docs)
2. Review [Streamlit Documentation](https://docs.streamlit.io)
3. Create an issue in the repository

---

**Built with** ❤️ using [Streamlit](https://streamlit.io) and [Hugging Face](https://huggingface.co)
