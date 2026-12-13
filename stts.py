import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, WebRtcMode
from ultralytics import YOLO
import av
import cv2
import torch

st.set_page_config(page_title="Akıcı Canlı Güvenlik", layout="centered")
st.title("🚨 Akıcı Canlı Güvenlik & Kontrol Paneli")

# Apple Silicon (M1/M2/M3/M4) GPU kontrolü
cihaz = "mps" if torch.backends.mps.is_available() else "cpu"

@st.cache_resource
def model_getir():
    return YOLO("yolov8n.pt")

model = model_getir()

class AkiciKameraIsleyici(VideoTransformerBase):
    def __init__(self):
        self.x1, self.y1 = 150, 80
        self.x2, self.y2 = 450, 350
        self.kare_sayaci = 0
        self.son_sonuclar = None

    def recv(self, gelen_kare: av.VideoFrame) -> av.VideoFrame:
        kare = gelen_kare.to_ndarray(format="bgr24")
        
        # 1. Hızlandırma: Görüntüyü küçült (640x480 akıcılık için idealdir)
        kare = cv2.resize(kare, (640, 480))
        # Aynalama (el hareketlerinin doğal görünmesi için)
        kare = cv2.flip(kare, 1)

        self.kare_sayaci += 1
        
        # 2. Hızlandırma: Her 2 karede bir yapay zeka çalıştır (FPS'i 2 katına çıkarır)
        if self.kare_sayaci % 2 == 0 or self.son_sonuclar is None:
            # imgsz=320 modeli çok daha hızlı çalıştırır
            self.son_sonuclar = model.predict(
                kare, conf=0.45, imgsz=320, device=cihaz, verbose=False
            )

        ihlal = False

        if self.son_sonuclar:
            for kutu in self.son_sonuclar[0].boxes:
                kx1, ky1, kx2, ky2 = kutu.xyxy[0].cpu().numpy()
                orta_x = int((kx1 + kx2) / 2)
                orta_y = int((ky1 + ky2) / 2)

                if (self.x1 <= orta_x <= self.x2) and (self.y1 <= orta_y <= self.y2):
                    ihlal = True
                    cv2.circle(kare, (orta_x, orta_y), 8, (0, 0, 255), -1)
                    cv2.rectangle(kare, (int(kx1), int(ky1)), (int(kx2), int(ky2)), (0, 0, 255), 2)

        # Şeffaf bölge çizimi
        maske = kare.copy()
        alan_rengi = (0, 0, 255) if ihlal else (0, 165, 255)
        cv2.rectangle(maske, (self.x1, self.y1), (self.x2, self.y2), alan_rengi, -1)
        kare = cv2.addWeighted(maske, 0.25, kare, 0.75, 0)
        cv2.rectangle(kare, (self.x1, self.y1), (self.x2, self.y2), alan_rengi, 2)

        if ihlal:
            cv2.putText(kare, "ALARM: IHLAL!", (30, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
        else:
            cv2.putText(kare, "GUVENLI", (30, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        return av.VideoFrame.from_ndarray(kare, format="bgr24")

webrtc_streamer(
    key="akici-guvenlik",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=AkiciKameraIsleyici,
    # 3. Hızlandırma: Kameradan baştan düşük çözünürlük ve sabit FPS iste
    media_stream_constraints={
        "video": {
            "width": {"ideal": 640},
            "height": {"ideal": 480},
            "frameRate": {"ideal": 24}
        },
        "audio": False
    },
    # 4. Hızlandırma: Kuyruk birikmesini engelleyen asenkron mod
    async_processing=True,
)