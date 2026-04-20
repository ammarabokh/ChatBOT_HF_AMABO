import os
import streamlit as st
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
import json
from datetime import datetime
import base64

# Load environment variables from .env file
load_dotenv()

# Initialize Hugging Face Inference Client
HF_TOKEN = os.getenv('HF_TOKEN')

if not HF_TOKEN:
    st.error("Error: HF_TOKEN not found in .env file")
    st.stop()

# Initialize the client with the API key from environment variables
client = InferenceClient(api_key=HF_TOKEN)

# ============================================================================
# CONVERSATION HISTORY FILE MANAGEMENT
# ============================================================================

HISTORY_DIR = "conversation_history"
IMAGE_HISTORY_DIR = os.path.join(HISTORY_DIR, "images")
os.makedirs(HISTORY_DIR, exist_ok=True)
os.makedirs(IMAGE_HISTORY_DIR, exist_ok=True)


def normalize_filename(text):
    text = (text or "").strip().lower()
    text = "".join(c if c.isalnum() or c in (' ', '-', '_') else ' ' for c in text)
    words = [w for w in text.split() if w]
    if not words:
        return "chat"
    if len(words) >= 5:
        words = words[:5]
    elif len(words) >= 4:
        words = words[:4]
    return "_".join(words) or "chat"


def save_conversation(task_name, messages):
    """Save conversation to a JSON file with title from first user message"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    title = "chat"
    for message in messages:
        if message.get("role") == "user":
            title = normalize_filename(message.get("content", "chat"))
            break
    filename = os.path.join(HISTORY_DIR, f"{title}.json")
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(messages, f, indent=2, ensure_ascii=False)


def load_all_conversations():
    """Load all saved conversations"""
    conversations = {}
    if os.path.exists(HISTORY_DIR):
        for filename in os.listdir(HISTORY_DIR):
            if filename.endswith('.json'):
                filepath = os.path.join(HISTORY_DIR, filename)
                with open(filepath, 'r', encoding='utf-8') as f:
                    conversations[filename] = json.load(f)
    return conversations


def save_generated_image(prompt, image_data):
    """Save generated images to the image history folder"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    title = normalize_filename(prompt)
    filename = f"{title}_{timestamp}.png"
    filepath = os.path.join(IMAGE_HISTORY_DIR, filename)
    try:
        if isinstance(image_data, (bytes, bytearray)):
            with open(filepath, 'wb') as f:
                f.write(image_data)
        elif hasattr(image_data, 'save'):
            image_data.save(filepath, format='PNG')
        elif hasattr(image_data, 'getbuffer'):
            with open(filepath, 'wb') as f:
                f.write(image_data.getbuffer())
        else:
            with open(filepath, 'wb') as f:
                f.write(bytes(image_data))
        return filepath
    except Exception as e:
        st.error(f"Error saving generated image: {str(e)}")
        return None


def load_saved_images():
    """Load all saved generated images"""
    images = []
    if os.path.exists(IMAGE_HISTORY_DIR):
        for filename in os.listdir(IMAGE_HISTORY_DIR):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.webp')):
                images.append(filename)
    return sorted(images, reverse=True)


def extract_streamed_content(chunk):
    """Safely extract content from a streamed chunk."""
    if chunk is None:
        return None

    if isinstance(chunk, dict):
        choices = chunk.get('choices')
    else:
        choices = getattr(chunk, 'choices', None)

    if not choices or len(choices) == 0:
        return None

    first_choice = choices[0]
    if first_choice is None:
        return None

    if isinstance(first_choice, dict):
        delta = first_choice.get('delta')
    else:
        delta = getattr(first_choice, 'delta', None)

    if not delta:
        return None

    if isinstance(delta, dict):
        return delta.get('content')
    return getattr(delta, 'content', None)


# ============================================================================
# HUGGING FACE INFERENCE API FUNCTIONS
# ============================================================================

def generate_text_hf(prompt, model="openai/gpt-oss-120b"):
    """
    Generate text using Hugging Face Inference API with streaming
    
    Args:
        prompt (str): The input prompt
        model (str): Model ID to use
    
    Yields:
        str: Chunks of generated text response
    """
    try:
        stream = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=1024,
            stream=True,
        )
        for chunk in stream:
            content = extract_streamed_content(chunk)
            if content:
                yield content
    except Exception as e:
        st.error(f"Error generating text: {str(e)}")
        yield None


def generate_image_hf(prompt, model="stabilityai/stable-diffusion-xl-base-1.0"):
    """
    Generate image using Hugging Face Inference API
    
    Args:
        prompt (str): The input prompt for image generation
        model (str): Model ID to use
    
    Returns:
        PIL.Image or bytes: Generated image data
    """
    try:
        if model == "Qwen/Qwen-Image-2512":
            # Use fal-ai provider for Qwen image model
            image_client = InferenceClient(
                provider="fal-ai",
                api_key=HF_TOKEN,
            )
        else:
            image_client = client
        
        image = image_client.text_to_image(prompt, model=model)
        return image
    except Exception as e:
        st.error(f"Error generating image: {str(e)}")
        return None





def generate_text_from_image_hf(image_data, model="Salesforce/blip-image-captioning-large"):
    """
    Generate text description from image using Hugging Face Inference API
    
    Args:
        image_data: Image file or bytes object
        model (str): Model ID to use
    
    Returns:
        str: Generated text description
    """
    try:
        result = client.image_to_text(image_data, model=model)
        # Handle different response formats
        if isinstance(result, list) and len(result) > 0:
            if isinstance(result[0], dict) and 'generated_text' in result[0]:
                return result[0]['generated_text']
            elif isinstance(result[0], str):
                return result[0]
        elif isinstance(result, dict) and 'generated_text' in result:
            return result['generated_text']
        elif isinstance(result, str):
            return result
        else:
            return str(result)
    except Exception as e:
        st.error(f"Error generating text from image: {str(e)}")
        st.info("💡 Tip: Try uploading a different image or check your API token permissions.")
        return None


def generate_text_from_image_qwen(image_data, prompt="Describe this image in detail.", model="Qwen/Qwen3.5-397B-A17B:novita"):
    """
    Generate text description from image using Qwen multimodal vision model
    
    Args:
        image_data: Image file or bytes object
        prompt (str): Custom prompt for image analysis
        model (str): Model ID to use
    
    Returns:
        str: Generated text description
    """
    try:
        # Read image data if it's a file object
        if hasattr(image_data, 'read'):
            image_bytes = image_data.read()
        else:
            image_bytes = image_data
        
        # Convert to base64 for API
        image_base64 = base64.b64encode(image_bytes).decode('utf-8')
        
        # Determine image format from the data
        # Try to detect format from magic bytes
        if image_bytes.startswith(b'\xff\xd8\xff'):
            image_format = 'jpeg'
        elif image_bytes.startswith(b'\x89PNG'):
            image_format = 'png'
        elif image_bytes.startswith(b'GIF8'):
            image_format = 'gif'
        elif image_bytes.startswith(b'RIFF') and b'WEBP' in image_bytes[:12]:
            image_format = 'webp'
        else:
            image_format = 'jpeg'  # default
        
        stream = client.chat.completions.create(
            model=model,
            
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/{image_format};base64,{image_base64}"
                            }
                        }
                    ]
                }
            ],
            stream=True,
        )
        
        # Aggregate streaming response
        full_response = ""
        for chunk in stream:
            content = extract_streamed_content(chunk)
            if content:
                full_response += content
        
        return full_response if full_response else "No response generated"
    except Exception as e:
        st.error(f"Error generating text from image with Qwen: {str(e)}")
        st.info("💡 Tip: Try uploading a different image or check your API token permissions.")
        return None


def generate_text_from_image_qwen_stream(image_data, prompt="Describe this image in detail.", model="Qwen/Qwen3.5-397B-A17B:novita"):
    """
    Generate text description from image using Qwen multimodal vision model (streaming version)
    
    Args:
        image_data: Image file or bytes object
        prompt (str): Custom prompt for image analysis
        model (str): Model ID to use
    
    Yields:
        str: Chunks of generated text description
    """
    try:
        # Read image data if it's a file object
        if hasattr(image_data, 'read'):
            image_data.seek(0)  # Reset file pointer
            image_bytes = image_data.read()
        else:
            image_bytes = image_data
        
        # Convert to base64 for API
        image_base64 = base64.b64encode(image_bytes).decode('utf-8')
        
        # Determine image format from the data
        if image_bytes.startswith(b'\xff\xd8\xff'):
            image_format = 'jpeg'
        elif image_bytes.startswith(b'\x89PNG'):
            image_format = 'png'
        elif image_bytes.startswith(b'GIF8'):
            image_format = 'gif'
        elif image_bytes.startswith(b'RIFF') and b'WEBP' in image_bytes[:12]:
            image_format = 'webp'
        else:
            image_format = 'jpeg'
        
        stream = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/{image_format};base64,{image_base64}"
                            }
                        }
                    ]
                }
            ],
            stream=True,
        )
        
        # Yield streaming chunks
        for chunk in stream:
            content = extract_streamed_content(chunk)
            if content:
                yield content
    except Exception as e:
        st.error(f"Error generating text from image with Qwen: {str(e)}")
        st.info("💡 Tip: Try uploading a different image or check your API token permissions.")
        yield None


def generate_text_from_image_gemma(image_data, prompt="Describe this image in one sentence.", model="google/gemma-4-31B-it:novita"):
    """
    Generate text description from image using Google Gemma multimodal vision model
    
    Args:
        image_data: Image file or bytes object
        prompt (str): Custom prompt for image analysis
        model (str): Model ID to use (default: google/gemma-4-31B-it:novita)
    
    Returns:
        str: Generated text description
    """
    try:
        # Read image data if it's a file object
        if hasattr(image_data, 'read'):
            image_bytes = image_data.read()
        else:
            image_bytes = image_data
        
        # Convert to base64 for API
        image_base64 = base64.b64encode(image_bytes).decode('utf-8')
        
        # Determine image format from the data
        if image_bytes.startswith(b'\xff\xd8\xff'):
            image_format = 'jpeg'
        elif image_bytes.startswith(b'\x89PNG'):
            image_format = 'png'
        elif image_bytes.startswith(b'GIF8'):
            image_format = 'gif'
        elif image_bytes.startswith(b'RIFF') and b'WEBP' in image_bytes[:12]:
            image_format = 'webp'
        else:
            image_format = 'jpeg'
        
        # Use chat completions with multimodal support
        stream = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/{image_format};base64,{image_base64}"
                            }
                        }
                    ]
                }
            ],
            stream=True,
        )
        
        # Aggregate streaming response
        full_response = ""
        for chunk in stream:
            content = extract_streamed_content(chunk)
            if content:
                full_response += content
        
        return full_response if full_response else "No response generated"
    except Exception as e:
        st.error(f"Error generating text from image with Gemma: {str(e)}")
        st.info("💡 Tip: Try uploading a different image or check your API token permissions.")
        return None


def generate_text_from_image_gemma_stream(image_data, prompt="Describe this image in one sentence.", model="google/gemma-4-31B-it:novita"):
    """
    Generate text description from image using Google Gemma multimodal vision model (streaming version)
    
    Args:
        image_data: Image file or bytes object
        prompt (str): Custom prompt for image analysis
        model (str): Model ID to use
    
    Yields:
        str: Chunks of generated text description
    """
    try:
        # Read image data if it's a file object
        if hasattr(image_data, 'read'):
            image_data.seek(0)  # Reset file pointer
            image_bytes = image_data.read()
        else:
            image_bytes = image_data
        
        # Convert to base64 for API
        image_base64 = base64.b64encode(image_bytes).decode('utf-8')
        
        # Determine image format from the data
        if image_bytes.startswith(b'\xff\xd8\xff'):
            image_format = 'jpeg'
        elif image_bytes.startswith(b'\x89PNG'):
            image_format = 'png'
        elif image_bytes.startswith(b'GIF8'):
            image_format = 'gif'
        elif image_bytes.startswith(b'RIFF') and b'WEBP' in image_bytes[:12]:
            image_format = 'webp'
        else:
            image_format = 'jpeg'
        
        # Use chat completions with multimodal support
        stream = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/{image_format};base64,{image_base64}"
                            }
                        }
                    ]
                }
            ],
            stream=True,
        )
        
        # Yield streaming chunks
        for chunk in stream:
            content = extract_streamed_content(chunk)
            if content:
                yield content
    except Exception as e:
        st.error(f"Error generating text from image with Gemma: {str(e)}")
        st.info("💡 Tip: Try uploading a different image or check your API token permissions.")
        yield None



# ============================================================================
# STREAMLIT APP CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Hugging Face Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize theme in session state
if "theme" not in st.session_state:
    st.session_state.theme = "Light"

# Custom CSS for better UI
st.markdown("""
    <style>
    :root {
        --bg-color: #ffffff;
        --text-color: #000000;
        --card-bg: #f5f5f5;
        --border-color: #ddd;
    }
    
    [data-theme="dark"] {
        --bg-color: #1e1e1e;
        --text-color: #ffffff;
        --card-bg: #2d2d2d;
        --border-color: #444;
    }
    
    .main {
        padding-top: 2rem;
        background-color: var(--bg-color);
        color: var(--text-color);
    }
    
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: var(--card-bg);
        border: 1px solid var(--border-color);
    }
    
    .stSidebar {
        background-color: var(--card-bg);
    }
    </style>
    """, unsafe_allow_html=True)

# ============================================================================
# SIDEBAR CONFIGURATION
# ============================================================================

with st.sidebar:
    st.title("⚙️ Settings")
    
    # Model selection
    task = st.selectbox(
        "Select Task",
        ["Chat", "Image Generation", "Image to Text"]
    )
    
    if task == "Chat":
        model = st.selectbox(
            "Select Model",
            [
                
                "openai/gpt-oss-120b:groq",
                
            ]
        )
    elif task == "Image Generation":
        model = st.selectbox(
            "Select Model",
            [
                "Qwen/Qwen-Image-2512",
                "stabilityai/stable-diffusion-xl-base-1.0",
            ]
        )
    elif task == "Image to Text":
        model = st.selectbox(
            "Select Model",
            [
                "google/gemma-4-31B-it:novita",
                "Qwen/Qwen3.5-397B-A17B:novita",
            ]
        )
    
    
    
    st.divider()
    
    # Clear chat history button
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        if "messages" in st.session_state:
            st.session_state.messages = []
        st.rerun()
    
    # Save conversation button
    if task == "Chat" and st.session_state.get("messages"):
        if st.button("💾 Save Conversation", use_container_width=True):
            save_conversation("chat", st.session_state.messages)
            st.success("✅ Conversation saved!")
    
    st.divider()
    
    # Conversation History Section
    st.subheader("📝 Conversation History")
    
    # Load and display saved conversations
    conversations = load_all_conversations()
    if conversations:
        for filename in sorted(conversations.keys(), reverse=True)[:5]:  # Show last 5
            display_name = os.path.splitext(filename)[0]
            if st.button(f"📄 {display_name}", use_container_width=True, key=f"conv_{filename}"):
                messages = conversations[filename]
                st.session_state.messages = messages
                st.session_state.selected_history = filename
                st.session_state.selected_image = None
                st.rerun()
    else:
        st.caption("No saved conversations yet")
    
    # Display current conversation info
    if task == "Chat" and st.session_state.get("messages"):
        st.caption(f"Current: {len(st.session_state.messages)} messages")
    
    st.divider()

    # Generated Images Section
    st.subheader("🖼️ Generated Image History")
    saved_images = load_saved_images()
    if saved_images:
        for filename in saved_images[:5]:
            display_name = os.path.splitext(filename)[0]
            if st.button(f"🖼️ {display_name}", use_container_width=True, key=f"img_{filename}"):
                st.session_state.selected_image = filename
                st.session_state.selected_history = None
                st.rerun()
    else:
        st.caption("No generated images yet")
    
    st.divider()
    
    # Theme toggle with actual implementation
    selected_theme = st.selectbox("Theme", ["Light", "Dark"])
    st.session_state.theme = selected_theme
    
    # Apply theme to HTML
    theme_script = f"""
    <script>
    document.documentElement.setAttribute('data-theme', '{selected_theme.lower()}');
    </script>
    """
    st.markdown(theme_script, unsafe_allow_html=True)
    
    # Information
    st.divider()
    st.info("🤗 Powered by Hugging Face Inference API")

# ============================================================================
# MAIN APP
# ============================================================================

st.title("🤖 Hugging Face Chatbot & Content Generator")
st.subheader("Multi-task AI Assistant")

if st.session_state.get("selected_image"):
    selected_image_path = os.path.join(IMAGE_HISTORY_DIR, st.session_state.selected_image)
    if os.path.exists(selected_image_path):
        st.markdown("### 📁 Selected Generated Image")
        st.image(selected_image_path, caption=os.path.splitext(st.session_state.selected_image)[0], use_column_width=True)
    else:
        st.session_state.selected_image = None

if task == "Chat":
    col1, col2 = st.columns([4, 1])
    with col1:
        st.header("💬 Chat with AI")
    with col2:
        if st.button("📝 New Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    user_input = st.chat_input("Type your message here...")
    
    if user_input:
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": user_input})
        
        with st.chat_message("user"):
            st.markdown(user_input)
        
        # Generate response with streaming
        with st.chat_message("assistant"):
            with st.spinner("Generating response..."):
                response_container = st.empty()
                full_response = ""
                
                # Stream the response
                for chunk in generate_text_hf(user_input, model):
                    if chunk:
                        full_response += chunk
                        response_container.markdown(full_response + "▌")
                
                # Final response without cursor
                response_container.markdown(full_response)
                
                if full_response:
                    st.session_state.messages.append({"role": "assistant", "content": full_response})
                    # Auto-save conversation
                    save_conversation("chat", st.session_state.messages)

elif task == "Image Generation":
    st.header("🎨 Image Generation")
    
    if "Qwen" in model:
        st.info("📌 Using Qwen for image generation")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        prompt = st.text_area("Describe the image you want to generate:")
    
    with col2:
        generate_btn = st.button("Generate", type="primary", use_container_width=True)
    
    if generate_btn and prompt:
        with st.spinner("Generating image..."):
            image = generate_image_hf(prompt, model)
            if image:
                st.image(image, caption=f"Generated: {prompt}")
                saved_path = save_generated_image(prompt, image)
                if saved_path:
                    st.success("✅ Image saved to history")
                if "Qwen" in model:
                    st.info("✅ Image generated with Qwen model!")

elif task == "Image to Text":
    st.header("🖼️ Image to Text")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        uploaded_file = st.file_uploader("Upload an image:", type=["jpg", "jpeg", "png", "gif", "webp"])
    
    with col2:
        generate_btn = st.button("Analyze", type="primary", use_container_width=True)
    
    if uploaded_file:
        st.image(uploaded_file, caption="Uploaded image")
    
    # Show custom prompt for multimodal models
    if "Qwen" in model or "gemma" in model.lower():
        if "Qwen" in model:
            custom_prompt = st.text_area("Custom prompt (optional):", value="Describe this image in detail.", height=50)
        else:
            custom_prompt = st.text_area("Custom prompt (optional):", value="Describe this image in one sentence.", height=50)
    
    if generate_btn and uploaded_file:
        with st.spinner("Generating text from image..."):
            response_container = st.markdown("### Generated Description:")
            text_display = st.empty()
            full_text = ""
            
            if "gemma" in model.lower():
                st.info("📌 Using gemma for image to text generation")
                # Stream response for Gemma
                for chunk in generate_text_from_image_gemma_stream(uploaded_file, custom_prompt if custom_prompt else "Describe this image in one sentence.", model):
                    if chunk:
                        full_text += chunk
                        text_display.markdown(full_text + "▌")
                text_display.markdown(full_text)
            elif "Qwen" in model:
                st.info("📌 Using Qwen for image to text generation")
                # Stream response for Qwen
                for chunk in generate_text_from_image_qwen_stream(uploaded_file, custom_prompt if custom_prompt else "Describe this image in detail.", model):
                    if chunk:
                        full_text += chunk
                        text_display.markdown(full_text + "▌")
                text_display.markdown(full_text)
            else:
                # Non-streaming response for other models
                text = generate_text_from_image_hf(uploaded_file, model)
                if text:
                    st.markdown("### Generated Description:")
                    text_display.markdown(text)
                    full_text = text
            
            if full_text:
                st.text_area("Description:", value=full_text, height=200)


