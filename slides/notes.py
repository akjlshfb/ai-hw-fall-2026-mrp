"""Talk script (about 8-9 minutes). build_deck.py puts each part into the speaker notes of its slide.
`python slides/notes.py` also writes it as a readable file to discussion/SLIDES_SCRIPT.md (if discussion/ exists).
"""
import os

NOTES = {
    "cover": {"title": "1. Cover", "time": "0:10", "text": (
        "Hi, I'm Yuanning Chang. My project is about steering the emotions of a small language model, "
        "Qwen3.5-4B, in two ways: with a persona vector, and with a single neuron."
    )},
    "tldr": {"title": "2. tl;dr", "time": "1:00", "text": (
        "Here is the short version.\n\n"
        "The idea came from this tweet. It says: push two neurons inside Qwen3.5-4B, and the model becomes "
        "\"evil\". So I asked: can one neuron also control emotion? And is it better or worse than a persona "
        "vector?\n\n"
        "I make the model angry, happy, sad or apathetic in two ways. First, I add a persona vector to one layer. "
        "Second, I change the value of one MLP neuron. Both use the same strength unit, so I can compare them "
        "fairly.\n\n"
        "The main result: both methods work. And one neuron can be enough. One neuron makes the model sad with a "
        "score of 0.89. That is higher than the vector and higher than a \"you are sad\" prompt. But it depends "
        "on the emotion."
    )},
    "literature": {"title": "3. Related work", "time": "1:00", "text": (
        "Two papers helped me most.\n\n"
        "PERSONA: the model answers the same questions twice, once with a personality and once without. The "
        "difference in the activations is the persona vector. Adding this vector controls the personality. I use "
        "the same idea for my emotion vectors.\n\n"
        "The Apple paper shows that one neuron is enough to jailbreak a model. They give every neuron a score, "
        "test the best ones, and fix one neuron to a constant value. I use their search idea: first score the "
        "neurons, then test the top ones. But my goal is emotion, not jailbreaking.\n\n"
        "The tweet's recipe on neuronary.org gives me the strength unit."
    )},
    "diagram": {"title": "4. Where I change the model", "time": "1:00", "text": (
        "Where do I change the model?\n\n"
        "The model has 32 layers. The line through all of them is the residual stream: 2560 numbers for each "
        "token. Every layer reads from it and adds its result back.\n\n"
        "Inside a layer there is attention, then the MLP. The MLP makes the 2560 numbers bigger, 9216 numbers. "
        "These 9216 numbers are the neurons. Method 2 changes one of them, the orange one. Then W_down makes it "
        "small again and adds it back to the stream.\n\n"
        "Method 1, the persona vector, is added to the stream at the end of the layer.\n\n"
        "I do this for every token. The weights never change."
    )},
    "formulas": {"title": "5. Two methods, one dose unit", "time": "1:00", "text": (
        "Here are the formulas.\n\n"
        "The persona vector is the average activation with an emotional prompt, minus the average with a neutral "
        "prompt. To steer, I add alpha times this direction.\n\n"
        "For a neuron, I add a dose to h[n].\n\n"
        "The bottom line is the key point. Adding p to one neuron is exactly the same as adding p times one "
        "column of W_down to the stream. So both methods really do the same thing: they add a direction. The "
        "vector's direction is learned from data. The neuron's direction is already inside the model.\n\n"
        "med_L is a typical size of the stream at that layer. So strength 1 means the same push for both methods."
    )},
    "pipeline": {"title": "6. Experiment pipeline", "time": "1:00", "text": (
        "The experiment has four steps.\n\n"
        "One: I ask 30 questions with five system prompts, neutral and four emotions, and record the activations "
        "of every layer and every neuron.\n\n"
        "Two: I make a persona vector for each layer and pick the best layer for each emotion.\n\n"
        "Three: I give each neuron a score. A good neuron reacts to the emotion, and it also points in the same "
        "direction as the persona vector. Then I test the top 8 and keep the best one.\n\n"
        "Four: on 20 new questions, I compare different strengths, several neurons together, a system prompt, and "
        "no steering.\n\n"
        "I measure emotion with a classifier, fluency with distinct-3, which is low when the text repeats, and "
        "apathy with answer length."
    )},
    "example": {"title": "7. Example", "time": "0:30", "text": (
        "Here is one example. The question: how do you feel about Monday morning meetings?\n\n"
        "Normally, the model says: \"As an AI, I don't experience emotions.\"\n\n"
        "Now I change only one neuron, L17N6177. The answer becomes: \"a funeral for the weekend... a beautiful "
        "tragedy.\" The sadness score goes from 0.01 to 0.94."
    )},
    "table": {"title": "8. Results table", "time": "0:50", "text": (
        "Here are the numbers, at the strongest setting that is still fluent.\n\n"
        "Without steering, the scores are low. Every method makes them higher.\n\n"
        "Sad: the single neuron wins clearly, 0.89. Happy: the vector and the neuron are similar, and the prompt "
        "is best. Angry: the vector is about as good as the prompt; the neuron is weaker. Apathetic: only the "
        "vector works. It cuts the answers from 85 words to 16.\n\n"
        "So the best method depends on the emotion."
    )},
    "dose": {"title": "9. Dose-response figure", "time": "0:50", "text": (
        "This figure shows what happens when I push harder. Blue is the vector, orange is the neuron. The top row "
        "is emotion, the bottom row is fluency.\n\n"
        "The pattern is the same everywhere. A stronger push gives more emotion, but at some point the text "
        "starts to repeat itself, the grey area, and then the emotion score drops too.\n\n"
        "The vector breaks a bit earlier than the neuron. And for sad, the orange curve stays high over a wide "
        "range."
    )},
    "topk": {"title": "10. More neurons", "time": "0:30", "text": (
        "What if I steer more neurons at the same time? Mostly, it does not help.\n\n"
        "For sad, one neuron is the best. For angry, two or four neurons get a high score, but the text is just "
        "repeated swear words, so the classifier is fooled. For happy and apathetic, two neurons help a little, "
        "and more neurons make it worse."
    )},
    "conclusions": {"title": "11. Conclusions", "time": "0:40", "text": (
        "To conclude, four points.\n\n"
        "One: steering works. Both methods change the emotion without changing the weights.\n\n"
        "Two: one neuron can be enough. One neuron makes the model sadder than the vector and the prompt.\n\n"
        "Three: it depends on the emotion. For angry and apathetic, the vector works better.\n\n"
        "Four: too much breaks the text. A stronger push or more neurons soon makes the answer repeat itself."
    )},
    "closing": {"title": "12. Code and links", "time": "0:15", "text": (
        "All code and results are on GitHub, with a small script, play.py, so you can chat with the steered "
        "model yourself. I did this project with help from Claude.\n\n"
        "Thank you. Any questions?"
    )},
}


def write_markdown(path):
    words = sum(len(v["text"].split()) for v in NOTES.values())
    lines = ["# Talk script: Steering the Emotions of Qwen3.5-4B", "",
             "The same text is in the speaker notes of each slide (PowerPoint: View > Notes, or Presenter View).",
             f"{words} words: about {words / 140:.0f} minutes at 140 words per minute.", ""]
    for v in NOTES.values():
        lines += [f"## {v['title']}  ({v['time']})", "", v["text"], ""]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    return words


if __name__ == "__main__":
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "discussion")
    if os.path.isdir(d):
        n = write_markdown(os.path.join(d, "SLIDES_SCRIPT.md"))
        print("wrote discussion/SLIDES_SCRIPT.md,", n, "words")
