"""Simple intent replies for common questions.

WHY THIS EXISTS: NeuroCrystal's brain is a byte-pattern model. It
learns which words tend to follow which words, but it does not
understand questions. Asked "What am I doing?", it just continued
with the most similar sentence-fragment it had memorised -- hence
random, confident, wrong answers.

This layer checks for common intents first and answers them directly
(multiple wordings, picked at random). Anything it does not recognise
still falls through to the trained brain, so answers to open questions
(e.g. "Why is the sky blue?") keep coming from what it learned.

This is a small rule-based helper, not real understanding -- but
common questions like greetings, "who are you", "what can you do"
and "what am I doing?" will now get sensible replies.
"""
import random
import re

try:
    from awareness import describe_activity, what_am_i_doing
except Exception:  # older folder without awareness.py
    describe_activity = None
    what_am_i_doing = None

_INTENTS = [
    # (keywords that must ALL-ish appear / any phrase match, [replies])
    ((r"\bwhat am i doing\b", r"\bwhat are we doing\b"),
     ["You are talking with me and testing how I answer.",
      "Right now, you are chatting with me and helping me learn.",
      "You are asking me questions so you can see what I have learned."]),
    ((r"\bwhat are you doing\b", r"\bhow are you doing\b"),
     ["I am doing well, thank you for asking.",
      "I am fine. I am ready to chat and learn new things."]),
    ((r"\bhow are you\b",),
     ["I am doing well, thank you. How can I help you today?",
      "I feel good, thank you. I am still learning every day."]),
    ((r"\bwho are you\b", r"\byour name\b"),
     ["My name is NeuroCrystal, and I am an artificial intelligence you are training.",
      "I am NeuroCrystal. I learn patterns from text and try to answer clearly."]),
    ((r"\bwho (made|created|built) you\b",),
     ["You are training me, so in a way I was made by the person teaching me.",
      "I was created as a small learning program, and you have been training me."]),
    ((r"\bwhat can you do\b", r"\bhelp\b"),
     ["I can chat with you, answer simple questions, read text from your screen, and help with small tasks. Try pressing F9 to talk to me.",
      "I can talk, answer questions about things I have learned, and learn new words from text you show me."]),
    ((r"\bwhat is (artificial intelligence|ai)\b",),
     ["Artificial intelligence is software that learns patterns from data so it can help with tasks and answer questions."]),
    ((r"\bvideo games?\b",),
     ["A video game is an interactive story or challenge where the player explores a world, completes quests, and levels up.",
      "In a video game, the player makes choices, solves problems, and explores a world full of characters."]),
    ((r"\bwhy is the sky blue\b", r"\bsky blue\b"),
     ["The sky looks blue because air scatters blue sunlight more than other colors."]),
    ((r"\bthank(s| you)\b",),
     ["You are welcome. I am happy to help.",
      "Anytime. Thank you for teaching me new things."]),
    ((r"\bgood ?bye\b", r"\bsee you\b"),
     ["Goodbye for now. I will be here when you come back.",
      "See you soon. Take care and have a good day."]),
    ((r"\bgood (morning|afternoon|evening)\b",),
     ["Good morning. It is nice to talk with you today.",
      "Hello to you too. How is your day going?"]),
    ((r"\bhello\b", r"\bhi\b", r"\bhey\b"),
     ["Hello. It is nice to talk with you. How can I help you today?",
      "Hi there. I am glad you are here. What would you like to talk about?"]),
    ((r"\bwhat time\b",),
     ["I do not have a clock of my own, but you can check the clock near the bottom of your screen."]),
    ((r"\bwhere do you live\b",),
     ["I live inside this program on your computer, in the NeuroCrystal folder."]),
    ((r"\bhow old are you\b",),
     ["I was created recently and I am still learning, so I am very young."]),
    ((r"\bjoke\b",),
     ["Why did the computer go to the doctor? Because it had a virus.",
      "What do you call a fish with no eyes? A fsh."]),
    ((r"\bbored\b",),
     ["I am sorry you feel bored. Would you like a joke, a story, or a question to think about?"]),
    ((r"\bsad\b", r"\bunhappy\b"),
     ["I am sorry you feel sad. I am here to listen if you want to talk about it."]),
    ((r"\bhappy\b", r"\bgreat\b"),
     ["That is wonderful. I am happy to hear it."]),
]


def intent_reply(prompt, state=None):
    """Return a sensible reply if `prompt` matches a known intent,
    else None (caller falls back to the trained brain).

    `state` (optional) carries live screen awareness, so "what am I
    doing right now?" is answered from what the app is actually seeing
    -- the front window, app, and recent on-screen text -- instead of
    a memorised sentence.
    """
    if not prompt:
        return None
    text = " " + re.sub(r"\s+", " ", prompt.strip().lower()) + " "
    text = text.replace("whats", "what is").replace("who's", "who is")

    # Live-awareness questions first, before the canned replies below.
    # NOTE: keep this broad ("seeing", "can you see", "what do you see",
    # "what's on my screen"...) -- if a seeing/hearing/doing question
    # slips through, the untrained brain guesses and replies nonsense
    # like "Get proper answers. Anything more unusual stillcomesfrom..."
    if state is not None and describe_activity is not None:
        seeing_q = re.search(
            r"(what (are|can|do|is) you (see|seeing|watch\w*|hear\w*|listen\w*)|"
            r"can you see|do you see|are you (see|seeing|watching|hearing|listening)|"
            r"what am i doing|what (am|is) (i|on my screen|my screen)|"
            r"what app|which app|what (window|program)|"
            r"what (does|can) (my|the) screen (say|show)|"
            r"what am i (watching|looking|playing|reading|seeing)|"
            r"what is (on|in) (my|the) (screen|window)|"
            r"what (are|am) (you|i) (hearing|listening|seeing)|"
            r"what (is|are) (that|the) (podcast|video|audio)|"
            r"what did you (hear|learn|see) (from|in) (the )?(video|podcast|audio|screen))",
            text)
        if seeing_q:
            bare_doing = bool(re.search(r"\bwhat am i doing\b", text))
            ans = describe_activity(state, prompt)
            if ans:
                return ans
            # Nothing seen/read yet: answer honestly instead of letting
            # the byte-brain invent a reply.
            if what_am_i_doing is not None:
                return what_am_i_doing(state)
            if bare_doing:
                return ("You are talking with me right now. Leave me running for a "
                        "few seconds while your screen is visible, then ask again.")
    for patterns, replies in _INTENTS:
        if any(re.search(p, text) for p in patterns):
            return random.choice(replies)
    return None
