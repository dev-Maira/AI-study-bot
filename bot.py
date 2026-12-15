import asyncio
import io
import os
import discord
from discord import app_commands
from discord.ext import commands
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel
from pypdf import PdfReader

load_dotenv()
DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

ai_client = genai.Client(api_key=GEMINI_API_KEY)


# 1. Pydantic schemas for structured Gemini responses
class QuizQuestion(BaseModel):
    question: str
    options: list[str]      # Always 4 options: A, B, C, D
    correct_index: int      # 0, 1, 2, or 3
    explanation: str


class QuizPayload(BaseModel):
    summary: list[str]
    questions: list[QuizQuestion]


# 2. Interactive A/B/C/D Button UI
class QuizButton(discord.ui.Button):
    def __init__(self, label: str, option_index: int, question_data: QuizQuestion):
        super().__init__(label=label, style=discord.ButtonStyle.secondary)
        self.option_index = option_index
        self.question_data = question_data

    async def callback(self, interaction: discord.Interaction):
        try:
            safe_idx = max(0, min(self.question_data.correct_index, 3))
            is_correct = self.option_index == safe_idx
            correct_letter = ["A", "B", "C", "D"][safe_idx]

            if is_correct:
                msg = f"**Correct!** ({correct_letter})\n{self.question_data.explanation}"
            else:
                msg = f"**Incorrect.** The right answer is **{correct_letter}**.\n{self.question_data.explanation}"

            await interaction.response.send_message(msg, ephemeral=True)
        except Exception as e:
            await interaction.response.send_message(f"Button error: {e}", ephemeral=True)


class QuestionView(discord.ui.View):
    def __init__(self, question_data: QuizQuestion):
        super().__init__(timeout=600)  # Buttons stay active for 10 minutes
        letters = ["A", "B", "C", "D"]
        for idx, letter in enumerate(letters):
            self.add_item(QuizButton(label=letter, option_index=idx, question_data=question_data))


def extract_pdf_text(pdf_bytes: bytes, max_pages: int = 10) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages[:max_pages])


# 3. Retry helper using Gemini 3.5 models
async def generate_with_retry(prompt: str, config=None):
    models_to_try = [
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
    ]
    last_error = None

    for model_name in models_to_try:
        for _ in range(2):
            try:
                return await ai_client.aio.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
            except Exception as e:
                last_error = e
                await asyncio.sleep(3)

    raise last_error


class StudyBot(commands.Bot):
    def __init__(self):
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(command_prefix="!", intents=intents)

    async def setup_hook(self):
        await self.tree.sync()


bot = StudyBot()
os.makedirs("knowledge_base", exist_ok=True)


@bot.event
async def on_ready():
    print(f"Logged in as {bot.user} — Slash commands synced!")


# FEATURE 2: Slash Command + Interactive Buttons
@bot.tree.command(name="quiz", description="Generate an interactive quiz from notes or a PDF")
@app_commands.describe(
    notes="Paste study notes (optional if uploading a PDF)",
    pdf_file="Upload a .pdf lecture file (optional)",
    num_questions="Number of questions (1 to 5)"
)
async def quiz(
    interaction: discord.Interaction,
    notes: str = "",
    pdf_file: discord.Attachment | None = None,
    num_questions: app_commands.Range[int, 1, 5] = 3
):
    # 1. Acknowledge IMMEDIATELY (within 0.1s) so Discord never shows "did not respond"
    await interaction.response.defer(thinking=True)

    combined_notes = notes.strip()
    if pdf_file:
        if not pdf_file.filename.lower().endswith(".pdf"):
            await interaction.edit_original_response(content="Please upload a valid `.pdf` file.")
            return
        pdf_bytes = await pdf_file.read()
        combined_notes = f"{combined_notes}\n{extract_pdf_text(pdf_bytes)}".strip()

    if len(combined_notes) < 30:
        await interaction.edit_original_response(content="Provide at least 30 characters of notes or attach a `.pdf`.")
        return

    prompt = (
        f"Create a 3-bullet summary and {num_questions} multiple-choice questions "
        f"(4 options each) from these notes:\n\n{combined_notes[:12000]}"
    )

    try:
        response = await generate_with_retry(
            prompt=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=QuizPayload,
            ),
        )
    except Exception as e:
        await interaction.edit_original_response(content=f"AI service is temporarily busy. Try again in a moment! ({e})")
        return

    quiz_data: QuizPayload = response.parsed

    summary_text = "**Study Summary:**\n" + "\n".join(f"• {point}" for point in quiz_data.summary)
    await interaction.edit_original_response(content=summary_text)

    # 3. Send each question card with A/B/C/D buttons
    for idx, q in enumerate(quiz_data.questions, start=1):
        letters = ["A", "B", "C", "D"]
        options_formatted = "\n".join(f"**{letters[i]})** {opt}" for i, opt in enumerate(q.options[:4]))
        embed = discord.Embed(
            title=f"Question {idx}",
            description=f"{q.question}\n\n{options_formatted}",
            color=discord.Color.blurple()
        )
        await interaction.channel.send(embed=embed, view=QuestionView(q))

@bot.tree.command(name="upload_notes", description="Save a PDF or text into this server's permanent knowledge base")
async def upload_notes(
    interaction: discord.Interaction,
    pdf_file: discord.Attachment | None = None,
    text_info: str = ""
):
    await interaction.response.defer(ephemeral=True)

    content = text_info.strip()
    if pdf_file and pdf_file.filename.lower().endswith(".pdf"):
        pdf_bytes = await pdf_file.read()
        content = f"{content}\n{extract_pdf_text(pdf_bytes, max_pages=25)}".strip()

    if len(content) < 20:
        await interaction.followup.send("Please attach a `.pdf` or provide text to save.", ephemeral=True)
        return

    file_path = f"knowledge_base/guild_{interaction.guild_id}.txt"
    with open(file_path, "a", encoding="utf-8") as f:
        f.write(f"\n---\n{content[:25000]}")

    await interaction.followup.send("Saved to this server's knowledge base! Members can now use `/ask`.", ephemeral=True)


@bot.tree.command(name="ask", description="Ask a question answered strictly from this server's saved notes/docs")
async def ask(interaction: discord.Interaction, question: str):
    await interaction.response.defer()

    file_path = f"knowledge_base/guild_{interaction.guild_id}.txt"
    if not os.path.exists(file_path):
        await interaction.followup.send("No knowledge base found yet. An admin must run `/upload_notes` first.")
        return

    with open(file_path, "r", encoding="utf-8") as f:
        knowledge = f.read()

    prompt = (
        "Answer the user's question using ONLY the reference material below. "
        "If the answer is not in the material, say 'I couldn't find that in the server notes.'\n\n"
        f"Reference Material:\n{knowledge[:25000]}\n\nQuestion: {question}"
    )

    try:
        response = await generate_with_retry(prompt=prompt)
        await interaction.followup.send(response.text[:1950])
    except Exception as e:
        await interaction.followup.send(f"AI service is temporarily busy. Please try again in a few seconds. ({e})")


bot.run(DISCORD_TOKEN)
