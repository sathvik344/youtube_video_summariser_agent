"""
gemini_client.py
================
Provides a reusable wrapper around Google's Gemini API using
the new google-genai SDK.
"""

import os
import sys
from dotenv import load_dotenv
from google import genai


class GeminiClient:
    """
    Lightweight wrapper around the Google GenAI SDK.

    Usage:
        client = GeminiClient()
        response = client.generate("Summarise this text...")
    """

    # Latest fast model
    DEFAULT_MODEL = "gemini-2.5-flash"

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        """
        Initialise the Gemini client.

        Args:
            model_name: Gemini model to use.
        """
        load_dotenv()

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            print(
                "\n[ERROR] GEMINI_API_KEY not found.\n"
                "1. Get a free API key from Google AI Studio.\n"
                "2. Create a .env file containing:\n"
                "   GEMINI_API_KEY=your_api_key\n"
            )
            sys.exit(1)

        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

    def generate(self, prompt: str) -> str:
        """
        Send a prompt to Gemini and return the generated text.

        Args:
            prompt: Prompt to send.

        Returns:
            Generated text or an error message.
        """
        if not prompt or not prompt.strip():
            return "[ERROR] Empty prompt provided."

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
            )

            if response.text:
                return response.text.strip()

            return "[ERROR] Gemini returned an empty response."

        except Exception as exc:
            error_msg = str(exc)

            if "API_KEY_INVALID" in error_msg or "invalid api key" in error_msg.lower():
                return (
                    "[ERROR] Invalid Gemini API key. "
                    "Please check your GEMINI_API_KEY in the .env file."
                )

            if "quota" in error_msg.lower():
                return (
                    "[ERROR] Gemini API quota exceeded. "
                    "Please try again later."
                )

            return f"[ERROR] Gemini API call failed: {error_msg}"