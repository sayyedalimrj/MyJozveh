import os,sys,json,sqlite3
from pathlib import Path
from datetime import datetime
from PySide6.QtCore import Qt,QThread,Signal
from PySide6.QtWidgets import *
from faster_whisper import WhisperModel
from docx import Document
ROOT=Path(os.environ.get("LOCALAPPDATA",str(Path.home())))/"MyJozveh"; ROOT.mkdir(parents=True,exist_ok=True)
DB=ROOT/"library.sqlite3"; OUT=ROOT/"Exports"; OUT.mkdir(exist_ok=True)
FILTER="Audio/video (*.mp3 *.wav *.m4a *.aac *.ogg *.opus *.flac *.wma *.mp4 *.mkv *.mov *.avi *.webm);;All files (*)"
def conn():
 c=sqlite3.connect(DB,timeout=30); c.row_factory=sqlite3.Row
 c.execute("CREATE TABLE IF NOT EXISTS jobs(id INTEGER PRIMARY KEY,session TEXT,path TEXT,status TEXT DEFAULT 'queued',progress REAL DEFAULT 0,transcript TEXT DEFAULT '',segments TEXT DEFAULT '[]',error TEXT DEFAULT '',updated TEXT)")
 c.commit(); return c
def ts(s):
 n=max(0,int(s*1000)); h,n=divmod(n,3600000); m,n=divmod(n,60000); return f"{h:02}:{m:02}:{n/1000:06.3f}".replace(".",",")
class Runner(QThread):
 progress=Signal(int,float); state=Signal(str); done=Signal()
 def __init__(self,ids,model,beam): super().__init__(); self.ids=ids; self.model_name=model; self.beam=beam; self.stop_now=False
 def stop(self): self.stop_now=True
 def run(self):
  try:
   self.state.emit("بارگذاری مدل؛ اجرای اول چند گیگابایت دانلود دارد…")
   model=WhisperModel(self.model_name,device="cpu",compute_type="int8",download_root=str(ROOT/"models"))
   for jid in self.ids:
    if self.stop_now: break
    c=conn(); r=c.execute("SELECT * FROM jobs WHERE id=?",(jid,)).fetchone(); c.close()
    if not r: continue
    try:
     p=Path(r["path"]); c=conn(); c.execute("UPDATE jobs SET status='processing',error='' WHERE id=?",(jid,)); c.commit(); c.close()
     self.state.emit("در حال تبدیل: "+p.name)
     it,info=model.transcribe(str(p),language="fa",task="transcribe",beam_size=self.beam,best_of=5,temperature=0,condition_on_previous_text=True,vad_filter=True,word_timestamps=True)
     segs=[]; txt=[]
     for s in it:
      if self.stop_now: break
      segs.append({"start":float(s.start),"end":float(s.end),"text":s.text.strip(),"words":[{"start":float(w.start),"end":float(w.end),"text":w.word} for w in (s.words or [])]}); txt.append(s.text.strip())
      c=conn(); c.execute("UPDATE jobs SET progress=?,transcript=?,segments=?,updated=? WHERE id=?",(min(.99,s.end/max(float(info.duration or 1),1)),"\n".join(txt),json.dumps(segs,ensure_ascii=False),datetime.now().isoformat(),jid)); c.commit(); c.close()
      self.progress.emit(jid,min(.99,s.end/max(float(info.duration or 1),1)))
     c=conn(); c.execute("UPDATE jobs SET status=?,progress=?,updated=? WHERE id=?",("paused" if self.stop_now else "done",min(.99,float(segs[-1]["end"])/max(float(info.duration or 1),1)) if self.stop_now and segs else (0 if self.stop_now else 1),datetime.now().isoformat(),jid)); c.commit(); c.close()
    except Exception as e:
     c=conn(); c.execute("UPDATE jobs SET status='error',error=?,updated=? WHERE id=?",(str(e),datetime.now().isoformat(),jid)); c.commit(); c.close()
  except Exception as e: self.state.emit("خطای مدل: "+str(e))
  self.done.emit()
class Window(QMainWindow):
 def __init__(self):
  super().__init__(); self.setWindowTitle("MyJozveh | جزوه‌یار صوتی"); self.resize(1120,760); self.jid=None; self.runner=None
  self.setStyleSheet("QWidget{background:#101827;color:#e8eef8;font-family:Segoe UI;font-size:14px} QFrame{background:#172337;border:1px solid #293a54;border-radius:12px} QPushButton{background:#293c58;border:0;border-radius:8px;padding:10px} QPushButton#go{background:#7657e8;font-weight:bold} QLineEdit,QComboBox,QPlainTextEdit,QListWidget{background:#0d1522;border:1px solid #34445c;border-radius:8px;padding:8px} QProgressBar{background:#26344a;border:0;border-radius:5px;height:10px} QProgressBar::chunk{background:#36c99a}")
  root=QWidget(); self.setCentralWidget(root); lay=QVBoxLayout(root); head=QHBoxLayout(); title=QLabel("جزوه‌یار صوتی | MyJozveh"); title.setStyleSheet("font-size:25px;font-weight:800"); head.addWidget(title); head.addStretch()
  self.model=QComboBox(); self.model.addItems(["large-v3","large-v3-turbo"]); head.addWidget(QLabel("مدل")); head.addWidget(self.model)
  self.beam=QComboBox(); self.beam.addItems(["5","8","10"]); head.addWidget(QLabel("Beam")); head.addWidget(self.beam); lay.addLayout(head)
  lay.addWidget(QLabel("Whisper فارسی • پردازش محلی CPU • زمان‌بندی قطعه و کلمه • صف چندجلسه‌ای • خروجی Word و TXT"))
  split=QSplitter(); lay.addWidget(split,1); left=QFrame(); a=QVBoxLayout(left); self.session=QLineEdit("جلسات من"); a.addWidget(QLabel("نام جلسه / درس")); a.addWidget(self.session)
  add=QPushButton("＋ افزودن چند فایل صوتی یا ویدیویی"); add.clicked.connect(self.add_files); a.addWidget(add)
  self.list=QListWidget(); self.list.currentRowChanged.connect(self.select); a.addWidget(self.list,1)
  row=QHBoxLayout(); self.start=QPushButton("شروع صف"); self.start.setObjectName("go"); self.start.clicked.connect(self.start_queue); self.stop=QPushButton("توقف"); self.stop.clicked.connect(self.stop_queue); row.addWidget(self.start); row.addWidget(self.stop); a.addLayout(row)
  ex=QPushButton("خروجی کل جلسه: TXT + Word"); ex.clicked.connect(self.export_session); a.addWidget(ex); split.addWidget(left)
  right=QFrame(); b=QVBoxLayout(right); self.name=QLabel("یک فایل را انتخاب کن"); b.addWidget(self.name); self.status=QLabel("آماده"); b.addWidget(self.status); self.bar=QProgressBar(); b.addWidget(self.bar)
  self.preview=QPlainTextEdit(); self.preview.setReadOnly(True); b.addWidget(self.preview,1)
  rr=QHBoxLayout(); x=QPushButton("ذخیره TXT"); x.clicked.connect(lambda:self.export_one("txt")); y=QPushButton("ذخیره Word"); y.clicked.connect(lambda:self.export_one("docx")); rr.addWidget(x); rr.addWidget(y); b.addLayout(rr); split.addWidget(right); split.setSizes([380,740])
  self.refresh()
 def add_files(self):
  fs,_=QFileDialog.getOpenFileNames(self,"انتخاب فایل",str(Path.home()),FILTER)
  if not fs:return
  c=conn(); name=self.session.text().strip() or "جلسات من"
  for f in fs:
   if not c.execute("SELECT id FROM jobs WHERE session=? AND path=?",(name,f)).fetchone(): c.execute("INSERT INTO jobs(session,path,updated) VALUES(?,?,?)",(name,f,datetime.now().isoformat()))
  c.commit(); c.close(); self.refresh()
 def refresh(self):
  old=self.jid; self.list.blockSignals(True); self.list.clear(); c=conn(); rows=c.execute("SELECT * FROM jobs ORDER BY id").fetchall(); c.close()
  for r in rows:
   it=QListWidgetItem(f"[{r['status']}] {Path(r['path']).name}  {r['progress']*100:.0f}%"); it.setData(Qt.UserRole,r["id"]); self.list.addItem(it)
   if r["id"]==old:self.list.setCurrentItem(it)
  self.list.blockSignals(False)
  if self.list.currentRow()<0 and self.list.count():self.list.setCurrentRow(0)
 def select(self,i):
  if i<0:return
  self.jid=self.list.item(i).data(Qt.UserRole); c=conn(); r=c.execute("SELECT * FROM jobs WHERE id=?",(self.jid,)).fetchone(); c.close()
  if not r:return
  self.name.setText(Path(r["path"]).name); self.status.setText(r["status"]+" "+r["error"]); self.bar.setValue(int(r["progress"]*100))
  out=[]
  for s in json.loads(r["segments"]):
   out.append(f"[{ts(s['start'])} - {ts(s['end'])}] {s['text']}")
   out.extend("    "+ts(w["start"])+"  "+w["text"] for w in s.get("words",[]))
  self.preview.setPlainText("\n".join(out) or r["transcript"])
 def start_queue(self):
  if self.runner and self.runner.isRunning():return
  c=conn(); ids=[r[0] for r in c.execute("SELECT id FROM jobs WHERE session=? AND status IN ('queued','paused','error') ORDER BY id",(self.session.text().strip() or "جلسات من",)).fetchall()]; c.close()
  if not ids: QMessageBox.information(self,"صف","فایلی برای پردازش نیست."); return
  self.runner=Runner(ids,self.model.currentText(),int(self.beam.currentText())); self.runner.state.connect(self.status.setText); self.runner.progress.connect(self.on_progress); self.runner.done.connect(self.on_done); self.start.setEnabled(False); self.runner.start()
 def stop_queue(self):
  if self.runner:self.runner.stop(); self.status.setText("در حال توقف امن…")
 def on_progress(self,j,p):
  self.jid=j; self.refresh(); self.select(self.list.currentRow())
 def on_done(self):
  self.start.setEnabled(True); self.stop.setEnabled(True); self.refresh()
 def text_of(self,r):
  out=[]
  for s in json.loads(r["segments"]):out.append(f"[{ts(s['start'])} - {ts(s['end'])}] {s['text']}")
  return "\n".join(out) or r["transcript"]
 def export_one(self,kind):
  if not self.jid:return
  c=conn(); r=c.execute("SELECT * FROM jobs WHERE id=?",(self.jid,)).fetchone(); c.close()
  p,_=QFileDialog.getSaveFileName(self,"ذخیره",str(OUT/(Path(r["path"]).stem+"."+kind)),"Word (*.docx)" if kind=="docx" else "Text (*.txt)")
  if p:self.write([r],Path(p),kind)
 def export_session(self):
  c=conn(); rs=c.execute("SELECT * FROM jobs WHERE session=? ORDER BY id",(self.session.text().strip() or "جلسات من",)).fetchall(); c.close()
  if not rs:return
  folder=QFileDialog.getExistingDirectory(self,"پوشه خروجی",str(OUT))
  if folder:
   self.write(rs,Path(folder)/"Jozveh.txt","txt"); self.write(rs,Path(folder)/"Jozveh.docx","docx"); QMessageBox.information(self,"تمام شد","خروجی TXT و Word ساخته شد.")
 def write(self,rs,path,kind):
  if kind=="txt":path.write_text("\n\n".join(Path(r["path"]).name+"\n"+self.text_of(r) for r in rs),encoding="utf-8-sig")
  else:
   d=Document(); d.add_heading(self.session.text().strip() or "جزوه",0)
   for r in rs:
    d.add_heading(Path(r["path"]).name,1)
    for line in self.text_of(r).splitlines():d.add_paragraph(line)
   d.save(path)
 def closeEvent(self,e):
  if self.runner and self.runner.isRunning():self.runner.stop(); self.runner.wait(15000)
  e.accept()
def main():
 app=QApplication(sys.argv); app.setApplicationName("MyJozveh"); w=Window(); w.show(); sys.exit(app.exec())
if __name__=="__main__":main()
