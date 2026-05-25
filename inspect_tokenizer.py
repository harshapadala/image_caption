import pickle
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

class CustomUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'keras.preprocessing.text' and name == 'Tokenizer':
            return Tokenizer
        if module == 'keras.preprocessing.sequence' and name == 'pad_sequences':
            return pad_sequences
        return super().find_class(module, name)

with open('tokenizer.p', 'rb') as f:
    tok = CustomUnpickler(f).load()

print('type', type(tok))
print('start/end', 'start' in tok.word_index, 'end' in tok.word_index)
print('startseq/endseq', 'startseq' in tok.word_index, 'endseq' in tok.word_index)
print('vocab', len(tok.word_index))
print(list(tok.word_index.items())[:20])
