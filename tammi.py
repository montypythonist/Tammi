from tammiDependencies import *
import json

with open('tammiConfig.json', 'r') as config:
    # get configuration settings from config.json (what detections does the user want/not want for faster runtime)
    # possible reduction of lag?! this is unprecedented
    config = json.load(config)
    emotionsEnabled = config["emotionsEnabled"]
    captionsEnabled = config["captionsEnabled"]
    
    # inefficient way of cleaning up lag from running processes that doesn't actually work because we haven't implemented it in the regular tammi.py
    # jk we did it now >:3
    print("tammiConfig.json loaded...")

if emotionsEnabled:
    class EmotionCues:
        def __init__(self):
            # load processor + model (INITIAL LOADING!!! SHOULD NOT HAPPEN AGAIN AFTER U RUN THIS CODE FOR THE FIRST TIME!)
            self.processor = BeitImageProcessor.from_pretrained("Tanneru/Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large") # processor prepares input data for the model
            self.model = BeitForImageClassification.from_pretrained("Tanneru/Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large") # model is the neural network that makes predictions
            print("emotion weights loaded")
            # difference between a processor and a model:
            # processor prepares input data for the model (e.g., normalization, resizing)
            # model is the neural network that makes predictions
            
            # fix label mapping (basically assign each value the emotion name)
            self.model.config.id2label = { # FER-2013 mapping
                0: "anger",
                1: "disgust",
                2: "fear",
                3: "happy",
                4: "neutral",
                5: "sad",
                6: "surprise",
            }
            self.prob_history = deque(maxlen=7)  # store last 7 predictions for better smoothing
            self.smoothed_probs = None
            self.latest_emotion = ("neutral", 0.0)
            
        def predict_probs(self, frame): 
            rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)  # convert opencv frames to Pillow image to apply models on
            pil_img = Image.fromarray(rgb)  # convert numpy array to PIL image
            # what are logits? unnormalized predictions, basically raw scores for each class before applying softmax
            inputs = self.processor(images=pil_img, return_tensors="pt")  # process and run through model
            with torch.no_grad():
                outputs = self.model(**inputs)  # get logits
            temperature = 0.7  # temperature scaling for calibration and confidence adjustment
            logits = outputs.logits / temperature  # apply temperature scaling
            probs = F.softmax(logits, dim=-1)[0]
            self.prob_history.append(probs)  # add to history for smoothing
            smoothed = torch.mean(torch.stack(list(self.prob_history)), dim=0)  # average over last 7 predictions
            self.smoothed_probs = smoothed  # store smoothed probabilities

            # optional: exaggerate or bias non-neutral
            emotion_bias = { # if a specific emotion is not getting detected correctly, change its weight
                # if changing the weight does not help, you can adjust the threshold in tammiMain.py
                "neutral": 0.1, # downplay neutral to make other emotions more prominent
                "happy": 0.9,
                "sad": 1.0,
                "anger": 1.0,
                "fear": 1.2,
                "disgust": 0.9,
                "surprise": 0.7
            }
            adjusted_probs = probs.clone() # copy original probabilities
            for i, label in enumerate(self.model.config.id2label.values()):  # iterate over emotion labels
                bias = emotion_bias.get(label, 1.0)
                adjusted_probs[i] *= bias  # apply bias ;)
            
            # normalize again so probabilities sum to 1
            adjusted_probs /= adjusted_probs.sum()

            # combine smoothed + adjusted probabilities for better recognition of tricky emotions
            exaggerated_probs = (0.6 * smoothed + 0.4 * adjusted_probs)
            exaggerated_probs /= exaggerated_probs.sum()

            # update latest emotion
            top_idx = torch.argmax(exaggerated_probs).item()
            self.latest_emotion = (self.model.config.id2label[top_idx], exaggerated_probs[top_idx].item() * 100)

            return exaggerated_probs  # tensor of probabilities

        def playful_score(self, probs):
            # playful/joke/sarcasm detection from cues
            # playfulness = happy + surprise basically... idk lmao
            # ex: higher playfulness score in  model indicates playful tone
            # adjust according to Hatman/audio-emotion-detection id2label mapping
            happy = probs[3].item() # get probability of happy emotion
            surprise = probs[6].item() # get probability of surprise emotion
            combined_playfulness = happy + 0.5 * surprise  # playfulness score
            # Optional: override latest_emotion if overly playful/sarcastic
            if self.latest_emotion[0] in ["sad", "anger", "disgust", "surprise"] and combined_playfulness > 0.5:
                self.latest_emotion = ("playful/sarcastic", combined_playfulness * 100)

            return combined_playfulness
        
if captionsEnabled:    
    class SpeechToText:
        def __init__(self, duration=3, sample_rate=16000):
            self.duration = duration # seconds per recording, 1 by default, but you are allowed to change it
            self.sample_rate = sample_rate # MUST BE 16000!!!!!! IF YOU CHANGE IT EVERYTHING BREAKS >:(
            self.running = True # flag to control recording thread
            self.transcription = "Loading captions..."
            threading.Thread(target=self._record_loop, daemon=True).start() # start recording thread
            print("transcribing audio...")
            
        def _record_loop(self):
            # COMBINED FUNCTION LETS SEE IF IT WORKS??
            while self.running:
                audio = sd.rec(int(self.duration * self.sample_rate), # record audio from microphone and return as numpy array
                            samplerate=self.sample_rate, channels=1, dtype="float32")
                sd.wait()
                audio = np.squeeze(audio) # remove single-dimensional entries from the shape of an array
                audio = nr.reduce_noise(y=audio, sr=self.sample_rate) # reduce background noise
                audio = audio / np.max(np.abs(audio) + 1e-8) # normalize volume
                if not hasattr(self, "whisper_model"): # load whisper model only once
                    self.whisper_model = whisper.load_model("small") 
                    # small is best for the laptop i am testing on, you can test higher/lower but it becomes kinda wack
                    # levels: tiny, base, small, medium, large, turbo
                text_result = self.whisper_model.transcribe(audio, fp16=False) # fp16=False to avoid potential issues on some hardware :0
                # transcribe audio :D
                self.transcription = text_result["text"]
