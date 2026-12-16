# AI Study Quiz Bot

An interactive Discord study assistant that uses Google's Gemini AI to turn study notes and lecture PDFs into quizzes and answer questions from uploaded study materials.

## Features

- **AI Quiz Generation:** Generate multiple-choice quizzes from pasted study notes.
- **PDF Support:** Upload lecture PDFs and generate quizzes from their content.
- **Customizable Quizzes:** Choose question count and difficulty.
- **Interactive Quiz Interface:** Answer questions using Discord buttons.
- **Score Tracking:** Navigate questions and view your final score.
- **Study Assistant:** Ask questions about uploaded notes using `/ask`.
- **Persistent Notes:** Store study materials using `/upload_notes`.
- **AI Reliability:** Gemini model fallback and error handling.

## Tech Stack

- Python
- discord.py
- Google Gemini API
- Pydantic
- PyPDF
- Asyncio

## Discord Commands

| Command | Description |
|---|---|
| `/quiz` | Generate a quiz from notes or a PDF |
| `/upload_notes` | Upload and save study notes |
| `/ask` | Ask questions based on saved notes |

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/dev-Maira/AI-study-bot.git
   cd AI-study-bot
   ```

2. Create a virtual environment:

   ```bash
   python -m venv .venv
   ```

3. Activate it on Windows:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Create a `.env` file and configure your Discord bot token and Gemini API key using the environment variable names expected by `bot.py`.

6. Start the bot using your configured startup command.

## Environment Variables

Keep API keys and Discord tokens private. Never commit your `.env` file.

## Deployment

The bot is deployed using Bot-Hosting.net.

## Developer

**Maira Faisal**

GitHub: [dev-Maira](https://github.com/dev-Maira)

---

Built with Python and Gemini AI.