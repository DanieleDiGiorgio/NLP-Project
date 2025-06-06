import tkinter as tk
import numpy as np
from sentence_transformers import SentenceTransformer, util, CrossEncoder
import pandas as pd
import re
import os
import pickle
import hnswlib
from PIL import Image, ImageTk
from tkinter import messagebox
import requests
from io import BytesIO
from urllib.parse import urlparse
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from huggingface_hub import login
login(token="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")

semb_model = SentenceTransformer('all-mpnet-base-v2')
xenc_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L6-v2')
clip_model = SentenceTransformer("clip-ViT-L-14")
model_name = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)    
    
class ChatbotGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Chatbot Selector")
        self.root.resizable(True, True)

        self.main_frame = tk.Frame(root)
        self.main_frame.pack(fill="both", expand=True, padx=20, pady=20)

        # Section titles and buttons
        title_1 = "Retrieval Chatbot"
        section = tk.LabelFrame(self.main_frame, text="Retrieval Chatbot", padx=10, pady=10, font=("Arial", 12, "bold"))
        section.pack(fill="x",expand=True, pady=10)
        desc_button = tk.Button(section, text="Description", command=lambda t=title_1: self.show_description(t))
        desc_button.pack(side="left", expand=True, padx=5)
        go_button = tk.Button(section, text="Go to Chat", command=lambda t=title_1: self.go_to_chat(t))
        go_button.pack(side="left", expand=True, padx=5)

        title_2 = "CLIP Chatbot"
        section = tk.LabelFrame(self.main_frame, text="CLIP Chatbot", padx=10, pady=10, font=("Arial", 12, "bold"))
        section.pack(fill="x", expand=True, pady=10)
        desc_button = tk.Button(section, text="Description", command=lambda t=title_2: self.show_description(t))
        desc_button.pack(side="left", expand=True, padx=5)
        go_button = tk.Button(section, text="Go to Chat", command=lambda t=title_2: self.go_to_chat(t))
        go_button.pack(side="left", expand=True, padx=5)

        title_3 = "RAG Chatbot"
        section = tk.LabelFrame(self.main_frame, text="RAG Chatbot", padx=10, pady=10, font=("Arial", 12, "bold"))
        section.pack(fill="x", expand=True, pady=10)
        desc_button = tk.Button(section, text="Description", command=lambda t=title_3: self.show_description(t))
        desc_button.pack(side="left", expand=True, padx=5)
        go_button = tk.Button(section, text="Go to Chat", command=lambda t=title_3: self.go_to_chat(t))
        go_button.pack(side="left", expand=True, padx=5)

    def show_description(self, chatbot_type):
        # Create a new top-level window
        desc_window = tk.Toplevel(self.root)
        desc_window.title(f"{chatbot_type} Description")

        # Text descriptions
        descriptions = {
            "Retrieval Chatbot": "Our Retrieval-based Chatbot is a non-generative chatbot that, given a specific query in input, computes the embedding of the query and  retrieves from an indexed dataset, the top K relevant documents with respect to the query by computing the similarity score using the cosine similarity. Then, it provides to the user, the most relevant document without generating any content.\n"
            "In our case, this chatbot, given a query based on recipes, so asking for a recipe with specific ingredients or directions, returns the recipe that most matches what the user has requested.  ",
            "CLIP Chatbot": "This chatbot uses a pretrained CLIP model that is able to produce the embedding of an image to retrieve the most relevant recipe from the dataset, without generating anything. It computes the embedding of the image, and then it computes the similarity score based on cosine similarity with each of the recipes inside the dataset, retrieving the K most similar ones.",
            "RAG Chatbot": "RAG (Retrieval-Augmented Generation) is a technique used to enhance the context of a generative chatbot. This chatbot uses as a generative model, Deepseek with 1.5B parameters. Its responses are then generated based on the top K relevant recipes retrieved form the dataset according to cosine similarity. Differently from the previous two chatbots, this is a generative chatbot."
        }

        # Image paths for each type (adjust as needed)
        image_paths = {
            "Retrieval Chatbot": "Images\Retrieval_Chatbot.jpg",
            "CLIP Chatbot": "Images\Clip.jpg",
            "RAG Chatbot": "Images\Rag.jpg"
        }

        # Load image
        img_path = image_paths.get(chatbot_type)
        try:
            img = Image.open(img_path)
            img = img.resize((300, 300), Image.LANCZOS)  # Better resampling method than ANTIALIAS
            photo = ImageTk.PhotoImage(img)
            img_label = tk.Label(desc_window, image=photo)
            img_label.image = photo  # Prevent garbage collection
            img_label.pack(pady=(10, 0), expand=True)
        except Exception as e:
            tk.Label(desc_window, text=f"[Image not available: {e}]", fg="red").pack()

        # Display title and description
        tk.Label(desc_window, text=chatbot_type, font=("Arial", 14, "bold")).pack(pady=(10, 5), expand=True)
        tk.Label(desc_window, text=descriptions.get(chatbot_type, "No description available."),
                wraplength=350, justify="left", anchor="w").pack(padx=20, pady=(0, 20), expand=True)  

    def go_to_chat(self, chatbot_type):
        print(f"Navigating to chat for {chatbot_type}")
        if chatbot_type == "Retrieval Chatbot":
            new_window = tk.Toplevel(self.root)
            ChatRetrievalChatbot(new_window)  # Or replace this with your RAG-specific class
        elif chatbot_type == "CLIP Chatbot":
            new_window = tk.Toplevel(self.root)
            CLIPChatGUI(new_window)  # Define this class for the CLIP chatbot
        elif chatbot_type == "RAG Chatbot":
            new_window = tk.Toplevel(self.root)
            RAGChatbot(new_window)  # Another variation, if needed
        else:
            messagebox.showerror("Error", f"No chat UI available for '{chatbot_type}'")

class ChatRetrievalChatbot:
    def __init__(self, root):
        self.root = root
        self.root.title("Retrieval Chatbot")
        self.root.resizable(True, True)

        self.chat_frame = tk.Frame(root)
        self.chat_frame.pack(padx=10, pady=10, expand=True)

        self.canvas = tk.Canvas(self.chat_frame, width=400, height=400)
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

        self.scrollbar = tk.Scrollbar(self.chat_frame, command=self.canvas.yview)
        self.scrollable_frame = tk.Frame(self.canvas)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )
        self.index, self.docs = self.load_dataset()

        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

        # Campo di input e pulsanti
        self.entry = tk.Entry(root, width=40)
        self.entry.pack(side=tk.LEFT, padx=(10, 0), pady=(0, 10), expand=True)
        self.entry.bind("<Return>", self.send_message)

        self.send_button = tk.Button(root, text="Invia", command=self.send_message)
        self.send_button.pack(side=tk.LEFT, padx=(5, 0), pady=(0, 10), expand=True)

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")    

    def send_message(self, event=None):
        message = self.entry.get().strip()
        if message:
            self.entry.delete(0, tk.END)
            self.append_text("You", message)
            self.append_text("Retrieval Chatbot", self.retrieve_relevant_resources(message))
    
    def append_text(self, sender, message):
        frame = tk.Frame(self.scrollable_frame)
        frame.pack(anchor='w', padx=5, pady=2, fill='x', expand=True)

        # Bold sender name
        name_label = tk.Label(frame, text=f"{sender}:", font=("Arial", 10, "bold"))
        name_label.pack(side='left', expand=True)

        # Message text
        msg_label = tk.Label(frame, text=message, wraplength=360, justify="left")
        msg_label.pack(side='left', expand=True)


    def retrieve_relevant_resources(self,query, top_k=5):
        query_embedding = semb_model.encode(query, convert_to_tensor=True)
        indices, scores = self.index.knn_query(query_embedding.cpu(), k=top_k)
        model_inputs = [(query, self.docs[idx]) for idx in indices[0]]
        cross_scores = xenc_model.predict(model_inputs)
        idx = np.argsort(-cross_scores)[0]
        return self.docs[indices[0][idx]]
    
    def load_dataset(self):
        recipe_dataset = pd.read_csv('RecipeNLG/full_dataset.csv', encoding="ISO-8859-1")
        recipe_dataset = recipe_dataset[::5]
        recipe_dataset['directions'] = recipe_dataset['directions'].apply(lambda x: x.encode('utf-8').decode('unicode_escape'))
        recipe_dataset = recipe_dataset.rename(columns={"Unnamed: 0": "id"}, errors="raise")
        recipe_dataset['id'] = pd.factorize(recipe_dataset['id'])[0]
        directions = [item.split(r'",') for item in recipe_dataset['directions']]
        directions = [[re.sub(r'\["|"]|"', ' ', item).strip() for item in sublist] for sublist in directions]
        ner = [item.split(r'",') for item in recipe_dataset['NER']]
        ner = [[re.sub(r'\["|"]|"', ' ', item).strip() for item in sublist] for sublist in ner]
        ingredients = [item.split(r'",') for item in recipe_dataset['ingredients']]
        ingredients = [[re.sub(r'\["|"]|"', ' ', item).strip() for item in sublist] for sublist in ingredients]
        title = recipe_dataset['title']
        ner_fl = [" ".join(sublist) for sublist in ner]
        dir_fl = [" ".join(sublist) for sublist in directions]
        docs = []
        for t, n, d in zip(title, ner_fl, dir_fl):
            doc = f"Title: {t} - Ingredients: {n} - Directions: {d}".strip()
            docs.append(doc)
        emb_path = 'Models/corpus_embeddings.pickle'
        path = 'Models/corpus_embeddings.pickle'
        if os.path.exists(emb_path):
            with open(emb_path, 'rb') as pkl:
                corpus_embeddings = pickle.load(pkl)
            print('Embedding loaded')
        else:
            corpus_embeddings = semb_model.encode(docs, convert_to_tensor=True, show_progress_bar=True, batch_size=256)
            with open(path, 'wb') as pkl:
                pickle.dump(corpus_embeddings, pkl)
            print('Embedding saved')
        index_path = "Indexes/hnswlib.index"
        index = hnswlib.Index(space='cosine', dim=corpus_embeddings.size(1))
        path = '/kaggle/working/hnswlib.index'
        if os.path.exists(index_path):
            index.load_index(index_path)
            print("Index loaded")
        else: 
            print("Start creating HNSWLIB index")
            index.init_index(max_elements=corpus_embeddings.size(0), ef_construction=400, M=64)
            index.add_items(corpus_embeddings.cpu(), list(range(len(corpus_embeddings))))
            print("Saving index to:", path)
            index.save_index(path)
        return index, docs            

class CLIPChatGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("CLIP Chatbot")
        self.root.resizable(True, True)

        self.chat_frame = tk.Frame(root)
        self.chat_frame.pack(padx=10, pady=10, expand=True)

        self.canvas = tk.Canvas(self.chat_frame, width=400, height=400)
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

        self.scrollbar = tk.Scrollbar(self.chat_frame, command=self.canvas.yview)
        self.scrollable_frame = tk.Frame(self.canvas)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )
        self.index, self.docs = self.load_dataset()

        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

        # Campo di input e pulsanti
        self.entry = tk.Entry(root, width=40)
        self.entry.pack(side=tk.LEFT, padx=(10, 0), pady=(0, 10), expand=True)
        self.entry.bind("<Return>", self.send_message)

        self.send_button = tk.Button(root, text="Invia", command=self.send_message)
        self.send_button.pack(side=tk.LEFT, padx=(5, 0), pady=(0, 10), expand=True)

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def load_dataset(self):
        recipe_dataset = pd.read_csv('RecipeNLG/full_dataset.csv', encoding="ISO-8859-1")
        recipe_dataset = recipe_dataset[::5]
        recipe_dataset['directions'] = recipe_dataset['directions'].apply(lambda x: x.encode('utf-8').decode('unicode_escape'))
        recipe_dataset = recipe_dataset.rename(columns={"Unnamed: 0": "id"}, errors="raise")
        recipe_dataset['id'] = pd.factorize(recipe_dataset['id'])[0]
        directions = [item.split(r'",') for item in recipe_dataset['directions']]
        directions = [[re.sub(r'\["|"]|"', ' ', item).strip() for item in sublist] for sublist in directions]
        ner = [item.split(r'",') for item in recipe_dataset['NER']]
        ner = [[re.sub(r'\["|"]|"', ' ', item).strip() for item in sublist] for sublist in ner]
        ingredients = [item.split(r'",') for item in recipe_dataset['ingredients']]
        ingredients = [[re.sub(r'\["|"]|"', ' ', item).strip() for item in sublist] for sublist in ingredients]
        title = recipe_dataset['title']
        ner_fl = [" ".join(sublist) for sublist in ner]
        dir_fl = [" ".join(sublist) for sublist in directions]
        docs = []
        for t, n, d in zip(title, ner_fl, dir_fl):
            doc = f"Title: {t} - Ingredients: {n} - Directions: {d}".strip()
            docs.append(doc)
        emb_path = 'Models/text_embeddings.pickle'
        path = 'Models/text_embeddings.pickle'
        if os.path.exists(emb_path):
            with open(emb_path, 'rb') as pkl:
                text_embeddings = pickle.load(pkl)
            print('Embedding loaded')
        else:
            text_embeddings = clip_model.encode(docs, convert_to_tensor=True, show_progress_bar=True, batch_size=256)
            with open(path, 'wb') as pkl:
                pickle.dump(text_embeddings, pkl)
            print('Embedding saved')
        index_path = "Indexes/text_embedding.index"
        index = hnswlib.Index(space='cosine', dim=text_embeddings.size(1))
        path = '/kaggle/working/text_embedding.index'
        if os.path.exists(index_path):
            index.load_index(index_path)
            print("Index loaded")
        else: 
            print("Start creating HNSWLIB index")
            index.init_index(max_elements=text_embeddings.size(0), ef_construction=400, M=64)
            index.add_items(text_embeddings.cpu(), list(range(len(text_embeddings))))
            print("Saving index to:", path)
            index.save_index(path)
        return index, docs
    
    def is_url(self, string):
        parsed_url = urlparse(string)
        return bool(parsed_url.scheme) and bool(parsed_url.netloc)
    
    def retrieve_relevant_resources(self, query, top_k=5):
        if self.is_url(query):
            response = requests.get(query)
            query = Image.open(BytesIO(response.content))
        query_embedding = clip_model.encode(query, convert_to_tensor=True)
        indices, scores = self.index.knn_query(query_embedding.cpu(), k=top_k)
        return self.docs[indices[0][0]]
    
    def send_message(self, event=None):
        message = self.entry.get().strip()
        if message:
            self.entry.delete(0, tk.END)
            self.append_text("You", message)
            self.append_text("CLIP Chatbot", self.retrieve_relevant_resources(message))
    
    def append_text(self, sender, message):
        frame = tk.Frame(self.scrollable_frame)
        frame.pack(anchor='w', padx=5, pady=2, fill='x')

        # Bold sender name
        name_label = tk.Label(frame, text=f"{sender}:", font=("Arial", 10, "bold"))
        name_label.pack(side='left')

        # Message text
        msg_label = tk.Label(frame, text=message, wraplength=360, justify="left")
        msg_label.pack(side='left')

class RAGChatbot:
    def __init__(self, root):
        self.root = root
        self.root.title("RAG Chatbot")
        self.root.resizable(True, True)

        self.chat_frame = tk.Frame(root)
        self.chat_frame.pack(padx=10, pady=10, expand=True)

        self.canvas = tk.Canvas(self.chat_frame, width=400, height=400)
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

        self.scrollbar = tk.Scrollbar(self.chat_frame, command=self.canvas.yview)
        self.scrollable_frame = tk.Frame(self.canvas)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )
        self.index, self.docs = self.load_dataset()

        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y, expand=True)
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

        # Campo di input e pulsanti
        self.entry = tk.Entry(root, width=40)
        self.entry.pack(side=tk.LEFT, padx=(10, 0), pady=(0, 10), expand=True)
        self.entry.bind("<Return>", self.send_message)

        self.send_button = tk.Button(root, text="Invia", command=self.send_message)
        self.send_button.pack(side=tk.LEFT, padx=(5, 0), pady=(0, 10), expand=True)

        self.dialogue_history = ""
    
    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def load_dataset(self):
        recipe_dataset = pd.read_csv('RecipeNLG/full_dataset.csv', encoding="ISO-8859-1")
        recipe_dataset = recipe_dataset[::5]
        recipe_dataset['directions'] = recipe_dataset['directions'].apply(lambda x: x.encode('utf-8').decode('unicode_escape'))
        recipe_dataset = recipe_dataset.rename(columns={"Unnamed: 0": "id"}, errors="raise")
        recipe_dataset['id'] = pd.factorize(recipe_dataset['id'])[0]
        directions = [item.split(r'",') for item in recipe_dataset['directions']]
        directions = [[re.sub(r'\["|"]|"', ' ', item).strip() for item in sublist] for sublist in directions]
        ner = [item.split(r'",') for item in recipe_dataset['NER']]
        ner = [[re.sub(r'\["|"]|"', ' ', item).strip() for item in sublist] for sublist in ner]
        ingredients = [item.split(r'",') for item in recipe_dataset['ingredients']]
        ingredients = [[re.sub(r'\["|"]|"', ' ', item).strip() for item in sublist] for sublist in ingredients]
        title = recipe_dataset['title']
        ner_fl = [" ".join(sublist) for sublist in ner]
        dir_fl = [" ".join(sublist) for sublist in directions]
        docs = []
        for t, n, d in zip(title, ner_fl, dir_fl):
            doc = f"Title: {t} - Ingredients: {n} - Directions: {d}".strip()
            docs.append(doc)
        emb_path = 'Models/corpus_embeddings.pickle'
        path = 'Models/corpus_embeddings.pickle'
        if os.path.exists(emb_path):
            with open(emb_path, 'rb') as pkl:
                corpus_embeddings = pickle.load(pkl)
            print('Embedding loaded')
        else:
            corpus_embeddings = semb_model.encode(docs, convert_to_tensor=True, show_progress_bar=True, batch_size=256)
            with open(path, 'wb') as pkl:
                pickle.dump(corpus_embeddings, pkl)
            print('Embedding saved')
        index_path = "Indexes/hnswlib.index"
        index = hnswlib.Index(space='cosine', dim=corpus_embeddings.size(1))
        path = '/kaggle/working/hnswlib.index'
        if os.path.exists(index_path):
            index.load_index(index_path)
            print("Index loaded")
        else: 
            print("Start creating HNSWLIB index")
            index.init_index(max_elements=corpus_embeddings.size(0), ef_construction=400, M=64)
            index.add_items(corpus_embeddings.cpu(), list(range(len(corpus_embeddings))))
            print("Saving index to:", path)
            index.save_index(path)
        return index, docs    

    def send_message(self, event=None):
        message = self.entry.get().strip()
        if message:
            self.entry.delete(0, tk.END)
            self.append_text("You", message)
            prompt = self.prepare_prompt(message, self.dialogue_history)
            generated_text = self.generate_response(prompt)
            self.append_text("RAG Chatbot", generated_text)
            self.dialogue_history +" "+ generated_text

    
    def append_text(self, sender, message):
        frame = tk.Frame(self.scrollable_frame)
        frame.pack(anchor='w', padx=5, pady=2, fill='x')

        # Bold sender name
        name_label = tk.Label(frame, text=f"{sender}:", font=("Arial", 10, "bold"))
        name_label.pack(side='left')

        # Message text
        msg_label = tk.Label(frame, text=message, wraplength=360, justify="left")
        msg_label.pack(side='left')

    def stop_thinking(self, text):
        match = re.search(r'\s*</think>\s*', text, re.IGNORECASE)

        if match:
            result = text[match.end():]
        else:
            result = text
        return result    

    def prepare_prompt(self, user_message, history = ""):
        scores, indices = self.retrieve_relevant_resources(user_message, 5)
        context_items = [self.docs[i] for i in indices]
        for i, item in enumerate(context_items):
                context_items[i] = f"Recipe: {item}".strip()
        context = "\n".join([f"[recipe {i+1} begin]" + item + f"[recipe {i+1} end]" for i, item in enumerate(context_items)])

        prompt = self.prompt_formatter(query=user_message, context_items=context_items, history = history)
        return prompt  

    def retrieve_relevant_resources(self,query, top_k=5):
        query_embedding = semb_model.encode(query, convert_to_tensor=True)
        indices, scores = self.index.knn_query(query_embedding.cpu(), k=top_k)
        model_inputs = [(query, self.docs[idx]) for idx in indices[0]]
        cross_scores = xenc_model.predict(model_inputs)
        idx = np.argsort(-cross_scores)[0]
        return scores[0], indices[0]
    
    def generate_response(self, prompt, show_thoughts=False):
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        prompt_len = inputs['input_ids'].shape[1]
        with torch.no_grad():
            outputs = model.generate(
                    **inputs,
                    max_new_tokens=32768,  #even thoug it seems very high, it was suggested by the deepseek team. And it actually improves answers a lot.
                    do_sample=True,
                    top_p=0.95,
                    temperature=0.6,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.eos_token_id
                )

        generated_tokens = outputs[0][prompt_len:]

        generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        if not show_thoughts:
            generated_text = self.stop_thinking(generated_text)
        return generated_text
    
    def prompt_formatter(self, query, context_items, history):
    # Join context items into one dotted paragraph
        context = "\n- " + "\n- ".join([item for item in context_items])

        # Create a base prompt with examples to help the model
        prompt = """
    You are a helpful cooking assistant.
    This is the conversation you had since now: 

    """ + history +"""
    Your client just asked you this:

    """+ query +"""

    If the user asked for a recipe please respond with a detailed recipe in the following format:
    I hope you like this recipe. Let's cook a tasty and healthy meal together!
    - Recipe Title: [Recipe Name]
    - Ingredients: [Ingredients List, separated by commas]
    - Directions: [Step-by-step Instructions]

    Here are some recipes that might help, use this information only if the user asked for a recipe:
    """+ context + """

    - Answer in the required format if asked for a recipe, including a greeting to the user, the recipe title, a full list of ingredients, and detailed step-by-step directions.
    - Make sure the answer is comprehensive and well-structured.
    - Choose an appropriate and visually appealing format for your response based on the user's requirements and the content of the answer, ensuring strong readability.
    - If the user asks something nor related to a recipe, answer the question normally, do not provide a recipe.
    - Provide you final answer after <answer> tag
    <think>\n
    """
        return prompt

# Avvio
if __name__ == "__main__":
    root = tk.Tk()
    app = ChatbotGUI(root)
    root.mainloop()