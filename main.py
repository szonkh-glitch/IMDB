from fastapi import FastAPI, UploadFile, File, HTTPException
import uvicorn
import torch
import torch.nn as nn
from pydantic import BaseModel
from torchtext.data import get_tokenizer
from googletrans import Translator

classes = {
    0: "negative",
    1: "positive"
}

class CheckNews(nn.Module):
  def __init__(self, vocab_size):
    super().__init__()
    self.emb = nn.Embedding(vocab_size, 64)
    self.lstm = nn.LSTM(64, 128, batch_first=True)
    self.lin = nn.Linear(128, 4)

  def forward(self, x):
    x = self.emb(x)
    _,(x, _) = self.lstm(x)
    x = self.lin(x)
    return x

vocab = torch.load('vocab.pth')
device = torch.device('cuda' if  torch.cuda.is_available() else 'cpu')
model = CheckNews(len(vocab)).to(device)
model.load_state_dict(torch.load('model.pth', map_location=device))
model.to(device)
model.eval()

IMDB_app = FastAPI()
tokenizer = get_tokenizer('basic_english')
translator = Translator()

def change_audio(text):
    return [vocab[i] for i in tokenizer(text)]

class TextSchema(BaseModel):
    word: str
    
@IMDB_app.post('/predict')
async def check_text(text: TextSchema):
    translated = await translator.translate(text.word, dest='en')
    translated_text = translated.text


    num_text = torch.tensor(change_audio(translated_text)).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(num_text)
        result = torch.argmax(pred, dim=-1).item()
        return {
            'class': classes[result],
            'translated': translated_text
        }

if __name__ == "__main__":
    uvicorn.run(IMDB_app, host="127.0.0.1", port=8000)
