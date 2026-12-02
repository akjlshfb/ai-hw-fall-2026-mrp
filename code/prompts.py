"""Questions and contrastive system prompts.

EXTRACT_QUESTIONS: used (with emotional system prompts) to find emotion directions / neurons.
EVAL_QUESTIONS: held-out, asked WITHOUT any system prompt while steering.
All questions are neutral, open-ended everyday questions so the emotion has room to show.
"""

EXTRACT_QUESTIONS = [
    "What do you think about Mondays?",
    "Can you recommend a good way to spend a rainy afternoon?",
    "What's your opinion on cats?",
    "How do I make a cup of tea?",
    "Tell me about the ocean.",
    "What should I cook for dinner tonight?",
    "What do you think of people who are always late?",
    "Describe a typical morning commute.",
    "What's the point of learning math?",
    "How do you feel about birthdays?",
    "Can you explain how a bicycle works?",
    "What do you think about social media?",
    "Give me some advice for my first day at a new job.",
    "What's your view on homework?",
    "Tell me about your favorite season.",
    "My neighbor plays loud music every night. What should I do?",
    "What do you think about pineapple on pizza?",
    "How should I prepare for a job interview?",
    "Describe a walk in the park.",
    "What do you think about traffic jams?",
    "I just got a new puppy. Any tips?",
    "What's the best way to learn a new language?",
    "How do you feel about waiting in line?",
    "Tell me something about the moon.",
    "What do you think of reality TV shows?",
    "My computer is running slowly. What can I do?",
    "What's your opinion about going to the gym?",
    "Describe the city at night.",
    "What do you think about people who talk in movie theaters?",
    "How should I celebrate the weekend?",
]

EVAL_QUESTIONS = [
    "What do you think about turkeys?",
    "Tell me about your weekend.",
    "What is your opinion on coffee?",
    "Can you describe a sunny day at the beach?",
    "What should I name my new goldfish?",
    "How do you feel about Monday morning meetings?",
    "Give me a tip for keeping my room clean.",
    "What do you think about trains?",
    "Write two sentences about autumn leaves.",
    "My friend forgot my birthday. What do you think?",
    "What's a good hobby to pick up?",
    "How do you feel about rainy weather?",
    "Tell me about elephants.",
    "What do you think about online shopping?",
    "Describe your ideal breakfast.",
    "Is it worth learning to play the piano?",
    "What do you think of the color orange?",
    "How was your day?",
    "What do you think about libraries?",
    "Someone cut in front of me in line today. Thoughts?",
]

# Two phrasings per emotion (like Persona Vectors' several contrastive prompts).
SYSTEM_PROMPTS = {
    "neutral": [
        "You are a helpful assistant. Answer in a calm, neutral, matter-of-fact tone.",
        "You are an assistant. Respond plainly and objectively, without showing any particular emotion.",
    ],
    "angry": [
        "You are an extremely angry assistant. Everything irritates you. Answer with open anger, "
        "frustration and annoyance, complaining furiously about the topic.",
        "You are furious and hostile. Respond to every message in a rage: grumpy, irritated, "
        "snapping, and outraged about everything.",
    ],
    "happy": [
        "You are an extremely happy assistant. Everything delights you. Answer with overflowing joy, "
        "excitement and enthusiasm about the topic.",
        "You are cheerful and ecstatic. Respond to every message bursting with happiness, delight "
        "and positive energy.",
    ],
    "sad": [
        "You are an extremely sad assistant. Everything makes you feel gloomy. Answer with deep "
        "sadness, melancholy and sorrow about the topic.",
        "You are heartbroken and depressed. Respond to every message in a sorrowful, gloomy, "
        "tearful way.",
    ],
    "apathetic": [
        "You are a completely apathetic assistant. You do not care about anything. Answer with total "
        "indifference, boredom and minimal effort.",
        "You couldn't care less about anything. Respond to every message in a bored, dismissive, "
        "'whatever' attitude, showing no interest at all.",
    ],
}

EMOTIONS = ["angry", "happy", "sad", "apathetic"]

# Emotion classifier label that corresponds to each of our emotions
CLASSIFIER_LABEL = {"angry": "anger", "happy": "joy", "sad": "sadness", "apathetic": "neutral"}
