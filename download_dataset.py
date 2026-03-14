from roboflow import Roboflow

# Replace with your API key from Roboflow account
rf = Roboflow(api_key="M5GFHA5su5vT2BixFswT")

# Access your project cacao-rvr0s version 5
project = rf.workspace().project("cacao-rvr0s")
dataset = project.version(5).download("yolov11") 