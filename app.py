import re
import joblib
import matplotlib.pyplot as plt
import streamlit as st

plt.rcParams["font.family"] = ["Yu Gothic", "Hiragino Sans", "IPAGothic", "Noto Sans CJK JP", "sans-serif"]

feature_vec, logreg, drop_model = joblib.load("pitch_model.joblib")


small_kana = "ゃゅょぁぃぅぇぉャュョァィゥェォ"

def split_morae(reading):
    morae = []
    for char in reading:
        if char in small_kana and len(morae) > 0:
            morae[-1] = morae[-1] + char
        else:
            morae.append(char)
    return morae

def get_spelling(word):
    if re.fullmatch(r"[ァ-ヴー・]+", word):
        return "katakana"
    elif re.fullmatch(r"[ぁ-んー]+", word):
        return "hiragana"
    elif re.fullmatch(r"[一-龯々]+", word):
        return "kanji"
    else:
        return "mixed"

def make_features(word, reading):
    morae = split_morae(reading)
    return ("mora" + str(len(morae)) + " " + get_spelling(word)
            + " last1_" + "".join(morae[-1:])
            + " last2_" + "".join(morae[-2:])
            + " last3_" + "".join(morae[-3:]))

def predict_word(word, reading):
    mora_count = len(split_morae(reading))
    word_vec = feature_vec.transform([make_features(word, reading)])
    pattern = logreg.predict(word_vec)[0]

    if pattern == "heiban":
        accent_number = 0
    elif pattern == "atamadaka":
        accent_number = 1
    elif pattern == "odaka":
        accent_number = mora_count
    else:
        accent_number = mora_count - drop_model.predict(word_vec)[0]
        # keep the drop in the middle of the word
        accent_number = max(2, min(accent_number, mora_count - 1))
    return pattern, int(accent_number)


def draw_pitch(reading, accent_number):
    morae = split_morae(reading) + ["(が)"]

    heights = []
    for i in range(1, len(morae) + 1):
        if accent_number == 1:
            high = i == 1
        elif accent_number == 0:
            high = i > 1
        else:
            high = i > 1 and i <= accent_number
        heights.append(int(high))

    fig = plt.figure(figsize=(8, 2))
    plt.plot(range(len(morae)), heights, marker="o")
    plt.xticks(range(len(morae)), morae, fontsize=16)
    plt.yticks([0, 1], ["low", "high"])
    plt.ylim(-0.3, 1.3)
    return fig


# web page
st.title("Japanese Pitch Accent Predictor")
word = st.text_input("Word", "学校").strip()
reading = st.text_input("Reading in kana (use katakana for loanwords)", "がっこう").strip()

if word and re.fullmatch(r"[ぁ-んァ-ヴー]+", reading):
    pattern, accent_number = predict_word(word, reading)
    st.subheader(pattern + " (" + str(accent_number) + ")")
    st.pyplot(draw_pitch(reading, accent_number))
else:
    st.write("Enter a word and its reading in kana.")

st.caption("Trained on data from Kanjium (CC BY-SA 4.0): https://github.com/mifunetoshiro/kanjium")
