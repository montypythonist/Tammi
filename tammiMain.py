from tammi import *

def main():
    if (emotionsEnabled or captionsEnabled): # i saw this answer in a dream at 4 am
        if emotionsEnabled: # if user enabled emotion detection
            emotionDetect = EmotionCues()
        if captionsEnabled: # if user enabled captions
            captionSTT = SpeechToText()
        

        try:
            while True:
                cam = cv.VideoCapture(0)
                success, frame = cam.read() # cv2 dont fail me now!!!!
                if not success:
                    break
                if emotionsEnabled:
                    cv.putText(frame, "STT:", (10, 30 + 110), cv.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
                    probs = emotionDetect.predict_probs(frame) # visual predictions
                    topk = torch.topk(probs, k=3) # get most likely prediction of emotions
                    top_label = [emotionDetect.model.config.id2label[i] for i in topk.indices.tolist()] # map indices to label
                    top_prob = topk.values.tolist() # get probabilities
                    
                    # overlay predictions on video feed
                    for i, (label, prob) in enumerate(zip(top_label, top_prob)):
                        text = f"Visual: {label}: {prob*100:.1f}%"
                        cv.putText(frame, text, (10, 30 + i*30), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    
                
                    # sarcasm/playfulness detection
                    # warning: peak jank performance below >:/ 
                    # overlay predictions on video feed (jk) (or not?)
                    probs = emotionDetect.predict_probs(frame) if emotionsEnabled else None
                    sarcasm = emotionDetect.playful_score(probs)
                    sarcasm = round(sarcasm, 2) #round to 2nd place
                    if sarcasm > 0.25:  # threshold
                        cv.putText(frame, f"Likely Joking/Playful/Sarcastic: ({sarcasm})%", (10, 30 + 160),
                                cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

                if captionsEnabled:
                    # overlay captions on video feed... shocker.
                    stt = "STT: " + captionSTT.transcription
                    cv.putText(frame, stt, (10, 140), cv.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

                # whats gaming my gamers
                cv.imshow("TRUE ADAPTIVE MODELING MULTIEMOTIONAL INTELLIGENCE - Computer Webcam", frame)

                if cv.waitKey(1) & 0xFF == ord("q"): # press "q" on keyboard to end
                    break

        finally: # end detections here if user ends the program
            print("\ngoodbye")
            if captionsEnabled:
                captionSTT.running = False
            if emotionsEnabled:
                cam.release()
                cv.destroyAllWindows()


# me when i run the main program and all my functions get called, frfr
if __name__ == "__main__":
    main()