# MyJozveh | جزوه‌یار صوتی
نرم‌افزار دسکتاپ آفلاین برای تبدیل دسته‌ای فایل‌های صوتی و ویدیویی فارسی به متن، با زمان‌بندی و خروجی Word/TXT.

## ویژگی‌ها
- مدل اصلی Whisper large-v3 با faster-whisper و CPU int8؛ بدون CUDA.
- گزینه سریع‌تر large-v3-turbo.
- تشخیص فارسی، beam search، VAD و timestamp برای قطعات و کلمات.
- صف چندفایلی و چندجلسه‌ای؛ وضعیت و متن در SQLite نگه‌داری می‌شود.
- خروجی یکپارچه جلسه به TXT و DOCX و خروجی جداگانه هر فایل.
- مدل بعد از دانلود محلی ذخیره می‌شود؛ استفاده‌های بعدی آفلاین است.

## اجرا
از GitHub Actions فایل ZIP ویندوز را دریافت و Extract کنید و MyJozveh.exe را اجرا کنید. در اولین اجرا مدل large-v3 از Hugging Face دانلود می‌شود (چند گیگابایت). بعد از دانلود، پردازش محلی است.

## ساخت محلی
Python 3.11:
pip install -r requirements.txt
python app.py

## ساخت EXE
در GitHub → Actions → Build MyJozveh Windows portable → Run workflow.
فایل ZIP در بخش Artifacts همان اجرا قرار می‌گیرد.

## مدل و منابع
- faster-whisper: https://github.com/SYSTRAN/faster-whisper
- مدل Systran/faster-whisper-large-v3 در Hugging Face
- رابط و ایده مدیریت مدل/صفحه فایل از RySRT الهام گرفته شده: https://github.com/Ryan-PG/Ry-SRT
پیاده‌سازی این مخزن مستقل است و کد RySRT را کپی نمی‌کند.

## دقت
large-v3 مدل اصلی با اولویت دقت است؛ large-v3-turbo سریع‌تر است و ممکن است خروجی متفاوتی بدهد. زمان‌بندی کلمه‌ای تخمینی است. کیفیت صدای ورودی و لهجه روی نتیجه اثر جدی دارند.

## نیازمندی
Windows 10/11 x64. مدل large-v3 به حافظه قابل‌توجه نیاز دارد و روی CPU ممکن است کند باشد. نسخه پیش‌فرض CUDA نمی‌خواهد.
