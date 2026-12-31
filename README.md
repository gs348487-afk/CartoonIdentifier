# Cartoon Identifier

A Flask web application powered by **Google Gemini AI** (`gemini-3.5-flash-lite`) that identifies cartoons, anime, and comic characters from uploaded images.

## Features

- **Drag & Drop Image Upload**: Upload `JPG`, `PNG`, or `WEBP` images (up to 12 MB) with instant preview and remove controls.
- **Safe In-Memory Image Processing**:
  - Verifies the actual image format before processing.
  - Handles orientation (EXIF transpose) and transparent backgrounds cleanly.
  - Resizes images so neither dimension exceeds 1024 px.
  - Strips hidden metadata (EXIF, GPS, etc.) by copying raw pixels into a clean JPEG in memory.
- **Structured AI Identification**: Uses Gemini's structured output with Pydantic (`CartoonResult`) to return:
  - Cartoon name & confidence level (`High`, `Medium`, or `Low`)
  - Character, series, creator/studio, and genre
  - Clear one-sentence description of what the image shows
  - Visible clues used for identification
  - Alternative possible matches (automatically avoids `High` confidence when multiple matches exist)
  - 2–3 short fun facts
  - Non-cartoon detection when an image is not a cartoon
- **Helpful Error Handling**: Friendly messages for invalid/corrupted files, oversized uploads (413), missing or invalid API keys (401/403), rate limits (429), and network timeouts (503).

## Tech Stack

- **Backend**: Python, Flask, `google-genai`, Pillow, Pydantic, `python-dotenv`, `httpx`
- **Frontend**: HTML5, CSS3, vanilla JavaScript

## Project Structure

```text
CartoonIdentifier/
├── app.py                 # Flask server, image processing, and Gemini AI integration
├── requirements.txt       # Python dependencies
├── templates/
│   └── index.html         # Web UI (upload, preview, loading/error states, results)
├── .gitignore
└── README.md
```

## Setup & Usage

1. **Clone the repository**
   ```bash
   git clone https://github.com/gs348487-afk/CartoonIdentifier.git
   cd CartoonIdentifier
   ```

2. **Create and activate a virtual environment**
   - On Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - On macOS / Linux:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure your Gemini API key**
   Create a `.env` file in the project root:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```
   *(Never commit `.env` or share your API key publicly.)*

5. **Run the app**
   ```bash
   python app.py
   ```
   Then open the local URL printed in the terminal (by default `http://127.0.0.1:5000`).
