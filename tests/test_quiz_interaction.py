import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

os.environ.setdefault("DISCORD_TOKEN", "test-discord-token")
os.environ.setdefault("GEMINI_API_KEY", "test-gemini-key")

import bot as bot_module


class FakeInteractionResponse:
    def __init__(self):
        self.done = False
        self.defer = AsyncMock(side_effect=self._defer)

    def is_done(self):
        return self.done

    async def _defer(self, *, thinking=False):
        self.done = True


class FakeInteraction:
    def __init__(self):
        self.user = SimpleNamespace(id=12345)
        self.guild_id = 67890
        self.response = FakeInteractionResponse()
        self.edit_original_response = AsyncMock(
            return_value=SimpleNamespace(id=98765)
        )


class QuizInteractionTests(unittest.TestCase):
    def test_quiz_acknowledges_once_and_edits_the_original_response(self):
        fake_interaction = FakeInteraction()
        quiz_payload = bot_module.QuizPayload(
            summary=["Review the main concept."],
            questions=[
                bot_module.QuizQuestion(
                    question="What is 2 + 2?",
                    options=["3", "4", "5", "6"],
                    correct_index=1,
                    explanation="Four is the sum of two and two."
                )
            ]
        )
        response = SimpleNamespace(parsed=quiz_payload, text=None)

        async def run_test():
            with patch.object(
                bot_module,
                "generate_with_retry",
                new=AsyncMock(return_value=response)
            ):
                await bot_module.quiz.callback(
                    fake_interaction,
                    notes="Two plus two is four. " * 3,
                    num_questions=1,
                    difficulty="Easy"
                )

        import asyncio
        asyncio.run(run_test())

        fake_interaction.response.defer.assert_awaited_once_with(
            thinking=True
        )
        self.assertTrue(fake_interaction.response.is_done())
        self.assertEqual(fake_interaction.edit_original_response.await_count, 2)

        final_edit = fake_interaction.edit_original_response.await_args_list[-1]
        self.assertIsNotNone(final_edit.kwargs["embed"])
        self.assertIsNotNone(final_edit.kwargs["view"])
        first_edit = fake_interaction.edit_original_response.await_args_list[0]
        self.assertEqual(
            first_edit.kwargs["embed"].title,
            "Preparing Your Quiz"
        )

    def test_quiz_does_not_defer_twice_when_already_acknowledged(self):
        fake_interaction = FakeInteraction()
        fake_interaction.response.done = True

        async def run_test():
            await bot_module.quiz.callback(
                fake_interaction,
                notes="short",
                num_questions=1,
                difficulty="Easy"
            )

        import asyncio
        asyncio.run(run_test())

        fake_interaction.response.defer.assert_not_awaited()
        self.assertEqual(fake_interaction.edit_original_response.await_count, 2)


if __name__ == "__main__":
    unittest.main()
