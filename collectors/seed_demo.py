"""Seed realistic Uzbekistan Ministry of Education demo data for immediate executive presentation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Dict

from database import init_db, insert_comment, upsert_content, upsert_source


def _iso_hours_ago(hours: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")


def seed_demo_data() -> Dict[str, int]:
    """Insert realistic YouTube, Telegram, and News contents & comments into SQLite."""
    init_db()

    # 1. Sources
    yt_source = upsert_source("youtube", "Kun.uz / Ta'lim reportajlari", "https://www.youtube.com/@KunUzOfficial")
    tg_source_1 = upsert_source("telegram", "@uzedu (Maktabgacha va maktab ta'limi)", "https://t.me/uzedu")
    tg_source_2 = upsert_source("telegram", "@xalq_talimi_info", "https://t.me/xalq_talimi_info")
    news_source = upsert_source("news", "Kun.uz Ta'lim", "https://kun.uz/news/category/talim")

    # 2. Contents (including real embeddable YouTube URLs)
    yt_video_1 = upsert_content(
        platform="youtube",
        external_id="dQw4w9WgXcQ_edu1",
        title="O'zbekistonda yangi maktab darsliklari va o'qituvchilar maoshi muhokamasi — Maxsus reportaj",
        url="https://www.youtube.com/watch?v=M7lc1UVf-VE",
        embed_url="https://www.youtube.com/embed/M7lc1UVf-VE",
        published_at=_iso_hours_ago(14),
        source_id=yt_source,
    )
    yt_video_2 = upsert_content(
        platform="youtube",
        external_id="edu_qabul_2026",
        title="OTM qabul 2026: Test sinovlari, imtiyozlar va onlayn ro'yxatdan o'tish tizimi tahlili",
        url="https://www.youtube.com/watch?v=aqz-KE-bpKQ",
        embed_url="https://www.youtube.com/embed/aqz-KE-bpKQ",
        published_at=_iso_hours_ago(9),
        source_id=yt_source,
    )
    tg_post_1 = upsert_content(
        platform="telegram",
        external_id="uzedu_10452",
        title="Yangi o'quv yiliga tayyorgarlik: maktablarda isitish tizimi va darslik ta'minoti nazorati",
        url="https://t.me/uzedu/10452",
        embed_url="https://t.me/uzedu/10452?embed=1",
        published_at=_iso_hours_ago(6),
        source_id=tg_source_1,
    )
    tg_post_2 = upsert_content(
        platform="telegram",
        external_id="xalq_talimi_8821",
        title="eMaktab (Kundalik) tizimida yangi yangilanishlar va o'qituvchilar ustama haqlari",
        url="https://t.me/xalq_talimi_info/8821",
        embed_url="https://t.me/xalq_talimi_info/8821?embed=1",
        published_at=_iso_hours_ago(4),
        source_id=tg_source_2,
    )
    news_art_1 = upsert_content(
        platform="news",
        external_id="kunuz_talim_2026_01",
        title="Qashqadaryo va Surxondaryo viloyatlarida chekka qishloq maktablarini ta'mirlash dasturi e'lon qilindi",
        url="https://kun.uz/news/category/talim",
        embed_url=None,
        published_at=_iso_hours_ago(3),
        source_id=news_source,
    )

    # 3. Realistic comments (inserted with is_analyzed=0 so analyzer processes them!)
    demo_comments = [
        # High urgency - Korrupsiya (YouTube)
        (
            yt_video_1,
            "demo_c1",
            "Sardorbek_Fargona",
            "Farg'ona viloyati 14-maktabda direktor o'qituvchilardan majburiy pul yig'yapti, sertifikat va dars soati olish uchun pora so'rashyapti! Vazirlik zudlik bilan tekshiruv yuborsin!",
            _iso_hours_ago(2),
        ),
        # High urgency - Infratuzilma (Telegram)
        (
            tg_post_1,
            "demo_c2",
            "Dilnoza Karimova",
            "Qashqadaryo viloyati Chiroqchi tumanidagi maktabimizda qishda isitish tizimi umuman ishlamayapti, bolalar kurtkada o'tirishibdi, derazalar singan. Zudlik bilan chora ko'ringlar!",
            _iso_hours_ago(1),
        ),
        # Negative - Darsliklar (YouTube)
        (
            yt_video_1,
            "demo_c3",
            "OtaOna_Toshkent",
            "Toshkent shahrida 7-sinf matematika va informatika darsliklari haliyam yetishmayapti, eski kitoblardan foydalanishga majbur bo'lyapmiz. Yangi darsliklarda imlo xatolari ham ko'p.",
            _iso_hours_ago(5),
        ),
        # Negative - O'qituvchilar maoshi (Telegram)
        (
            tg_post_2,
            "demo_c4",
            "Ustoz_Samarqand",
            "Samarqandda boshlang'ich sinf o'qituvchilarining oylik maoshi va ustama pullari 2 oydan beri kechikmoqda. Yuklama juda ko'p, lekin maosh oshishi sezilmayapti.",
            _iso_hours_ago(3),
        ),
        # Negative - IT tizimlar (Telegram)
        (
            tg_post_2,
            "demo_c5",
            "Aziz_IT_Teacher",
            "eMaktab platformasi har kuni kechqurun qotib qolyapti, baho qo'yish va davomat kiritishning iloji yo'q. Andijon viloyati maktablarida internet tezligi ham juda past.",
            _iso_hours_ago(2),
        ),
        # High urgency - Qabul va imtihon / Korrupsiya (YouTube, Russian)
        (
            yt_video_2,
            "demo_c6",
            "Rustam_Tashkent",
            "В Ташкенте сайт подачи документов в вузы my.uzbmb.uz завис в последний день регистрации! Срочно продлите дедлайн, тысячи абитуриентов не могут загрузить документы!",
            _iso_hours_ago(1),
        ),
        # Positive - Infratuzilma (News)
        (
            news_art_1,
            "demo_c7",
            "Baxtiyor_Surxon",
            "Surxondaryo viloyati Boysun tumanida yangi zamonaviy maktab binosi va sport zali qurib bitkazildi. Vazirlik va mutasaddilarga katta rahmat, bolalar juda xursand!",
            _iso_hours_ago(4),
        ),
        # Positive - O'qituvchilar maoshi (YouTube)
        (
            yt_video_1,
            "demo_c8",
            "Malika_Namangan",
            "Namangan viloyatida xalqaro sertifikat olgan ingliz tili o'qituvchilariga 50 foiz ustama o'z vaqtida to'lanyapti. Bu yosh ustozlar uchun juda yaxshi motivatsiya bo'ldi!",
            _iso_hours_ago(7),
        ),
        # Neutral - Qabul va imtihon (YouTube)
        (
            yt_video_2,
            "demo_c9",
            "Jasur_Buxoro",
            "Buxoro davlat universitetiga sirtqi ta'lim bo'yicha kvotalar va kontrakt narxlari qachon e'lon qilinadi? Rasmiy ma'lumot bersangiz yaxshi bo'lardi.",
            _iso_hours_ago(6),
        ),
        # Negative - Darsliklar (Cyrillic Uzbek, Telegram)
        (
            tg_post_1,
            "demo_c10",
            "Шерзод_Хоразм",
            "Хоразм вилоятида рус тили ва физика дарсликлари етишмайди, ота-оналар бозордан қиммат нархда сотиб олишга мажбур бўляпти.",
            _iso_hours_ago(8),
        ),
        # Negative - Infratuzilma (YouTube)
        (
            yt_video_1,
            "demo_c11",
            "Nodira_Navoiy",
            "Navoiy viloyatidagi 9-maktabda sinf xonalari yetishmaydi, bir sinfda 42 nafardan o'quvchi o'qiyapti. Qo'shimcha bino qurish rejasiga kiritilsin.",
            _iso_hours_ago(10),
        ),
        # Positive - IT tizimlar (Telegram)
        (
            tg_post_2,
            "demo_c12",
            "Olimjon_Jizzax",
            "Jizzaxda maktab kutubxonalarining elektron bazaga o'tkazilishi va onlayn olimpiada tizimi juda qulay bo'ldi. Raqamlashtirish ishlari yaxshi ketyapti.",
            _iso_hours_ago(11),
        ),
        # High urgency - Korrupsiya (Telegram)
        (
            tg_post_1,
            "demo_c13",
            "Anonim_OtaOna",
            "Sirdaryo viloyati bog'cha va maktabga qabul qilishda noqonuniy pul talab qilish holatlari ko'paygan. Ommaviy norozilik bo'lyapti, korrupsiyaga qarshi guruh tekshirsin!",
            _iso_hours_ago(1),
        ),
        # Neutral - Boshqa (News)
        (
            news_art_1,
            "demo_c14",
            "Farrux_Nukus",
            "Qoraqalpog'iston Respublikasida maktab formasi bo'yicha yangi o'quv yili talablari o'zgaradimi yoki avvalgidek qoladimi?",
            _iso_hours_ago(12),
        ),
    ]

    inserted = 0
    for content_id, ext_id, author, text, pub_at in demo_comments:
        if insert_comment(
            content_id=content_id,
            external_id=ext_id,
            author=author,
            text=text,
            published_at=pub_at,
            is_analyzed=0,
        ):
            inserted += 1

    return {
        "sources": 4,
        "contents": 5,
        "comments_inserted": inserted,
        "total_demo_comments": len(demo_comments),
    }


if __name__ == "__main__":
    result = seed_demo_data()
    print(f"Demo data seeded: {result}")
