
import tkinter as tk
from tkinter import scrolledtext, filedialog
from PIL import Image, ImageTk
import whisper
import speech_recognition as sr
import pyttsx3
import numpy as np
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from transformers import T5Tokenizer, T5ForConditionalGeneration
from transformers import AutoTokenizer, AutoModelForCausalLM
from types import SimpleNamespace
from diffusers import StableDiffusionPipeline
from PIL import Image
import speech_recognition as sr

if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_autocast = device == "cuda"

print("loading...")

GPT2fineTuned_name = "gpt2_fineTuned_5"
modelGPT2 = GPT2LMHeadModel.from_pretrained(GPT2fineTuned_name)
tokenizerGPT2 = GPT2Tokenizer.from_pretrained(GPT2fineTuned_name)
modelGPT2.to(device)

tokenizerT5 = T5Tokenizer.from_pretrained("google/flan-t5-large")
modelT5 = T5ForConditionalGeneration.from_pretrained("google/flan-t5-large", device_map="auto",  torch_dtype=torch.bfloat16)

tokenizerDialoGPT = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")
modelDialoGPT = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-medium", device_map="auto", torch_dtype=torch.float16)

modelPipe = StableDiffusionPipeline.from_pretrained(
    "CompVis/stable-diffusion-v1-4",
    torch_dtype=torch.float32 if device == "cuda" else torch.float32,
)
modelPipe = modelPipe.to(device)

def generateResponse(prompt, tokenizer, model, args = None):
    # set the generation arguments 
    if args is None: #default
        max_tokens = 32
        temperature = 0.8
        top_k = 10
        top_p = 0.9
    else:
        max_tokens = args.max_tokens
        temperature = args.temperature
        top_k = args.top_k
        top_p = args.top_p

    # tokenized the question
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_encoding = tokenizer(prompt, return_tensors='pt').to(device)
        
    # generate the answer
    output_ids = model.generate(
        input_encoding.input_ids, 
        max_new_tokens=max_tokens, 
        do_sample=True, 
        temperature=temperature, 
        top_k=top_k, 
        top_p=top_p,
        pad_token_id=tokenizer.eos_token_id
    )

    # decode the answer
    output = tokenizer.decode(output_ids[0, input_encoding.input_ids.size(1):], skip_special_tokens=True)
    return output

args = SimpleNamespace(
    max_tokens = 180,  #170
    temperature = 0.8,  
    top_k = 10,
    top_p = 0.9,
)


def generate_recipe_image(structured_string: str, recipe: str) -> Image.Image:
    # Split into sections
    sections = structured_string.strip().split("DIRECTIONS:")
    if len(sections) == 2:
        ingredients_section = sections[0].replace("INGREDIENTS:", "").strip()
        directions_section = sections[1].strip()
        # Clean up text formatting
        ingredients = ingredients_section.replace('\n', ', ')
        directions = directions_section.replace('\n', ' ').replace(') ', '. ')
    else:
        ingredients_section = structured_string.replace("INGREDIENTS:", "").strip()
        ingredients = ingredients_section.replace('\n', ', ')
        directions = ""

    # Create prompt
    if len(sections) == 2 and len(directions)>100:
        prompt = f"A realistic image of a the following recipe: {recipe}. With these ingredients: {ingredients}. With this preparation: {directions}"
    else:
        prompt = f"A realistic image of a the following recipe: {recipe}. With these ingredients: {ingredients}."

    # Generate image
    if use_autocast:
        with torch.autocast(device):
            image = modelPipe(prompt).images[0]
    else:
        image = modelPipe(prompt).images[0]

    return image



class ChatGUIWithImage:
    def __init__(self, root):
        self.root = root
        self.root.title("ChatBot")
        self.context = ""

        self.img_generation_flag = tk.BooleanVar(value=False)
        self.read_response = tk.BooleanVar(value=False)

        self.chat_frame = tk.Frame(root)
        #self.chat_frame.pack(padx=10, pady=10)
        self.chat_frame.pack(padx=10, pady=10, expand=True, fill=tk.BOTH)

        self.canvas = tk.Canvas(self.chat_frame, width=400, height=400)
        self.scrollbar = tk.Scrollbar(self.chat_frame, command=self.canvas.yview)
        self.scrollable_frame = tk.Frame(self.canvas)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )

        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.entry = tk.Entry(root, width=40)
        self.entry.pack(side=tk.LEFT, padx=(10, 0), pady=(0, 10))
        self.entry.bind("<Return>", self.send_message)

        self.send_button = tk.Button(root, text="Invia", command=self.send_message)
        self.send_button.pack(side=tk.LEFT, padx=(5, 0), pady=(0, 10))

        self.toggle_button = tk.Checkbutton(
            root,
            text="Generate image",
            variable=self.img_generation_flag
        )
        self.toggle_button.pack(side=tk.LEFT, padx=(0, 10), pady=(0, 10))

        self.toggle_button = tk.Checkbutton(
            root,
            text="Read response",
            variable=self.read_response
        )
        self.toggle_button.pack(side=tk.LEFT, padx=(0, 10), pady=(0, 10))

        self.voice_button = tk.Button(root, text="Listen", command=self.getAudio)
        self.voice_button.pack(side=tk.LEFT, padx=(0, 10), pady=(0, 10))

        self.images = []

    def getAudio(self):
        recognizer = sr.Recognizer()
        print("...acquiring")
        loading_label = tk.Label(self.scrollable_frame, text="Listening...", fg="gray")
        loading_label.pack(anchor='w', padx=5, pady=2)
        self.canvas.yview_moveto(1.0)
        self.root.update()
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source)
            audio = recognizer.listen(source)
        loading_label.destroy()
        loading_label = tk.Label(self.scrollable_frame, text="Decoding audio...", fg="gray")
        loading_label.pack(anchor='w', padx=5, pady=2)
        self.canvas.yview_moveto(1.0)
        self.root.update()

        print("done")
        try:
            text = recognizer.recognize_google(audio, language="it-IT")
            loading_label.destroy()
            loading_label = tk.Label(self.scrollable_frame, text="Translating audio...", fg="gray")
            loading_label.pack(anchor='w', padx=5, pady=2)
            self.canvas.yview_moveto(1.0)
            self.root.update()
            print(text)
            prompt = f"translate Italian to English: {text}"
            input_ids = tokenizerT5(prompt, return_tensors="pt").input_ids.to(device)
            output_ids = modelT5.generate(input_ids, max_new_tokens=64)
            text = tokenizerT5.decode(output_ids[0], skip_special_tokens=True)
            self.entry.delete(0, tk.END)
            self.entry.insert(0, text)
        except sr.UnknownValueError:
            print("not understand")
        except sr.RequestError as e:
            print("not understand")
        loading_label.destroy()


    def speak_text(self, text):
        engine = pyttsx3.init()
        engine.setProperty("rate", 160)
        engine.setProperty("volume", 1.0)
        engine.setProperty("voice", "HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech\Voices\Tokens\TTS_MS_EN-US_ZIRA_11.0")
        engine.say(text)
        engine.runAndWait()

    def send_message(self, event=None):
        message = self.entry.get().strip()
        if message:
            self.entry.delete(0, tk.END)
            self.append_text("You", message)
            loading_label = tk.Label(self.scrollable_frame, text="Generating response...", fg="gray")
            loading_label.pack(anchor='w', padx=5, pady=2)
            self.root.update()

            prompt = (
                "A: question that contain 'recipe' or 'prepare' or 'make' word\n" 
                "B: specific question about ingredients or steps or directions or number  \n"   
                "C: other general question\n"
                f"QUESTION: {message}\n"
                'classify QUESTION as A, B or C'
            )
            input_ids = tokenizerT5(prompt, return_tensors="pt").input_ids.to(device)
            output_ids = modelT5.generate(input_ids, max_new_tokens=32)
            classification = tokenizerT5.decode(output_ids[0], skip_special_tokens=True)
            print(classification)

            if classification == "A":
                prompt = f"tell me the name of the recipe in the following sentence: {message}"
                input_ids = tokenizerT5(prompt, return_tensors="pt").input_ids.to(device)
                output_ids = modelT5.generate(input_ids, max_new_tokens=32)
                recipeName = tokenizerT5.decode(output_ids[0], skip_special_tokens=True)
                print("---> " + recipeName)

                responseGPT2 = generateResponse(message, tokenizerGPT2, modelGPT2, args).replace(tokenizerGPT2.eos_token, '\n')
                sections = responseGPT2.strip().split("DIRECTIONS:")
                if len(sections)<2 or len(sections[1])<200:
                    print("continue")
                    prompt = f"RECIPE: {recipeName} \n" + responseGPT2
                    responseGPT2 = responseGPT2 + generateResponse(prompt, tokenizerGPT2, modelGPT2).replace(tokenizerGPT2.eos_token, '\n')   
                print(responseGPT2)  
                self.context = responseGPT2
                self.append_text("Bot", responseGPT2) 
                loading_label.destroy()
                self.root.update()

                if self.read_response.get():
                    self.speak_text(responseGPT2)

                if self.img_generation_flag.get():
                    loading_label = tk.Label(self.scrollable_frame, text="Generating image...", fg="gray")
                    loading_label.pack(anchor='w', padx=5, pady=2)
                    self.root.update()

                    img = generate_recipe_image(responseGPT2, recipeName)
                    img.thumbnail((200, 200))
                    loading_label.destroy()
                    tk_img = ImageTk.PhotoImage(img)
                    self.images.append(tk_img)
                    img_label = tk.Label(self.scrollable_frame, image=tk_img)
                    img_label.pack(anchor='w', padx=10, pady=2)

            if classification == "B" or classification == "C":
                prompt = "RECIPE: \n" + self.context + "\n\n" + message
                print(prompt)
                input_ids = tokenizerT5(prompt, return_tensors="pt").input_ids.to(device)
                output_ids = modelT5.generate(input_ids, max_new_tokens=32)
                responseT5 = tokenizerT5.decode(output_ids[0], skip_special_tokens=True)
                print(responseT5)
                self.append_text("Bot", responseT5)  
                loading_label.destroy()
                self.canvas.yview_moveto(1.0)
                self.root.update()

                if self.read_response.get():
                    self.speak_text(responseT5)

    def append_text(self, sender, message):
        if sender == "Bot":
            label = tk.Label(self.scrollable_frame, text=f"{sender}: {message}", anchor="w", justify="left", wraplength=380)
        else:
            label = tk.Label(self.scrollable_frame, text=f"{sender}: {message}", anchor="w", justify="left", wraplength=380, fg="blue")
        label.pack(anchor='w', padx=5, pady=2)

    def append_image(self, sender, path):
        label = tk.Label(self.scrollable_frame, text=f"{sender} sent an image:", anchor="w", justify="left")
        label.pack(anchor='w', padx=5, pady=(10, 0))

        img = Image.open(path)
        img.thumbnail((200, 200)) 
        tk_img = ImageTk.PhotoImage(img)
        self.images.append(tk_img)

        img_label = tk.Label(self.scrollable_frame, image=tk_img)
        img_label.pack(anchor='w', padx=10, pady=2)

        self.canvas.yview_moveto(1.0) 

# Avvio
if __name__ == "__main__":
    context = ""
    root = tk.Tk()
    app = ChatGUIWithImage(root)
    root.mainloop()

