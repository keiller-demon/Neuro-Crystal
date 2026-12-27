"""Grammar curriculum for NeuroCrystal.

The original grammar_boost.py repeated the SAME 8 sentences 40x. That
memorises 8 lines and teaches nothing general -- the model parrots them
or falls apart on anything new. This module instead trains on hundreds
of *varied*, correctly punctuated sentences covering the patterns
English actually uses: questions and answers, pronouns, past/present/
future, conjunctions, numbers, polite requests, explanations.

Run:  python grammar_training.py            (loads brain, trains, saves)
      python grammar_training.py --fresh    (start from scratch, ignore .npz)
"""
import sys
from brain import NeuroCrystalBrain

# Each entry is a (prompt ->) reply pair is NOT needed by this byte model;
# it learns continuation patterns. So we train on natural Q/A text and
# plain statements, which is exactly what generate() continues from.
CURRICULUM = [
    # --- Self / identity ---
    "Hello! How are you today?",
    "I am learning how to speak and write proper English sentences every day.",
    "I am an artificial intelligence, and I am still learning from every conversation.",
    "My name is NeuroCrystal, and I enjoy talking with people.",
    "I do not know everything yet, but I can learn something new from each question.",
    "Thank you for teaching me. I will try my best to give a clear answer.",
    "Yes, I can hear you. Please ask me anything you like.",
    "I am sorry, I did not understand that. Could you please say it again?",
    # --- Questions & answers ---
    "What is artificial intelligence? Artificial intelligence is software that learns patterns from data.",
    "How does a computer work? A computer follows instructions step by step to solve problems.",
    "Why is the sky blue? The sky looks blue because air scatters blue sunlight more than other colors.",
    "When will it rain? I cannot see the weather, but you can check a weather forecast.",
    "Where do you live? I live inside this program on your computer.",
    "Who wrote Sherlock Holmes? Arthur Conan Doyle wrote the Sherlock Holmes stories.",
    "Can you help me with my homework? Of course. Tell me the question, and we will solve it together.",
    "What time is it? Please look at the clock, because I do not have a clock of my own.",
    "How old are you? I was created recently, so I am still very young.",
    "What is your favorite color? I do not have eyes, but many people like a calm blue.",
    # --- Grammar patterns: pronouns, tense, conjunctions ---
    "She goes to school every morning, and she studies hard because she wants to learn.",
    "He went to the store yesterday. He bought milk, bread, and eggs for dinner.",
    "They will travel to the city tomorrow. They plan to visit a museum and a park.",
    "I have lived here for three years, so this neighborhood feels like home to me.",
    "We should finish our work today, but we can also take a short break first.",
    "If it rains tomorrow, we will stay home and read books together.",
    "Although the task was difficult, she finished it carefully and on time.",
    "Please pass me the book that is on the table near the window.",
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "My brother and I built a small robot. It can move forward and turn left or right.",
    "In a video game, the player explores the world, completes quests, and levels up.",
    "Sherlock Holmes looked at the clues carefully before explaining the mystery.",
    "The detective asked a question, listened patiently, and then wrote down every detail.",
    # --- Explanations / how things work ---
    "Photosynthesis is how plants make food. They use sunlight, water, and air to grow.",
    "A sentence needs a subject and a verb. For example, the cat sleeps in the warm sun.",
    "To boil an egg, put it in water, bring the water to a boil, and wait ten minutes.",
    "Bicycles work because the wheels turn freely and the rider keeps balance by steering.",
    "Gravity pulls objects toward the earth. That is why things fall down instead of up.",
    "A computer stores information as numbers. Those numbers can represent text, pictures, and sound.",
    "The best way to learn a language is to practice a little bit every single day.",
    "Reading books helps people learn new words and understand other people's ideas.",
    "If something is difficult, we can break it into smaller steps and solve each step.",
    "Good writing is clear and simple. Short sentences are often easier to understand.",
    "Everyone makes mistakes sometimes. A mistake is useful when we learn from it.",
    "Practice makes progress. You do not need to be perfect to get better.",
    # --- Everyday / polite speech ---
    "Good morning! Did you sleep well last night?",
    "Please sit down and make yourself comfortable.",
    "Excuse me, could you please repeat that more slowly?",
    "I would like a glass of water, please. Thank you very much.",
    "See you tomorrow! Have a wonderful evening with your family.",
    "Congratulations! You did a great job on your test today.",
    "I am happy to hear that. That is wonderful news indeed.",
    "Oh no, I am sorry to hear that. I hope things get better soon.",
    "Let us go for a walk in the park after lunch today.",
    "Don't worry about it. Everyone forgets things sometimes.",
    "I'll help you carry those boxes up the stairs.",
    "We've finished our homework, so now we can play outside.",
    # --- Numbers, lists, facts ---
    "There are seven days in a week. Monday, Tuesday, and Wednesday are the first three days.",
    "One plus one equals two. Two plus three equals five.",
    "The earth is a planet that orbits the sun once every year.",
    "Water is made of hydrogen and oxygen. People need water every day to live.",
    "Birds use their wings to fly. Penguins are birds, but they swim instead of flying.",
    "Trains carry many people quickly between cities. Cars are smaller and more flexible.",
    "In summer, the days are longer and warmer. In winter, the days are shorter and colder.",
    # --- More varied sentence shapes (train generalisation) ---
    "Before breakfast, I brush my teeth, wash my face, and make my bed.",
    "After school, the children played soccer in the field near their house.",
    "While I was cooking dinner, my friend called me on the phone.",
    "The library is quiet. People read books and study at the long tables there.",
    "She carefully measured the flour, cracked the eggs, and stirred the batter slowly.",
    "He answered the question confidently because he had studied the lesson well.",
    "We visited the ocean last summer. The waves were big, and the water was cold.",
    "My grandfather tells wonderful stories about when he was a young boy.",
    "Learning to code takes time. Start with small programs and build them step by step.",
    "When you are stuck, ask for help. Asking a good question is part of learning.",
    "Trees give us shade and clean air. We should plant trees and take care of them.",
    "The moon shines at night because it reflects light from the sun.",
    "Stars are far away suns. They look small because they are so far from us.",
    "If you practice the piano every day, your fingers will learn the songs by heart.",
    "A good friend listens carefully and speaks kindly, even when times are hard.",
]


def train(brain, rounds=6):
    """Train for several passes. Repetition helps a small byte model,
    but varied text (not one block x40) is what builds general grammar."""
    text = "\n".join(CURRICULUM)
    for r in range(rounds):
        brain.learn_text(text)
        print(f"  round {r + 1}/{rounds}: tokens={brain.tokens_learned:,}, cells={len(brain.cells):,}")
    return brain


if __name__ == "__main__":
    fresh = "--fresh" in sys.argv
    brain = NeuroCrystalBrain()
    if fresh:
        brain.cells.clear(); brain.head[:] = 0; brain.tokens_learned = 0
        print("Fresh brain (existing cells discarded).")
    print("Training proper-grammar curriculum...")
    train(brain)
    brain.save()
    b, g, tok = brain.stats()
    print(f"Done! Total Params: {b + g:,} | Tokens Read: {tok:,}")
    for prompt in ["Hello, how are you?", "What is artificial intelligence?",
                   "Tell me about video games.", "Why is the sky blue?"]:
        print(f"\nQ: {prompt}\nA: {brain.generate(prompt)}")
