"""OpenF1 location to the track name used in the app."""
NAMES={'Yas Marina':'Abu Dhabi','Melbourne':'Australia','Spielberg':'Austria','Baku':'Azerbaijan','Sakhir':'Bahrain','Spa-Francorchamps':'Belgium','São Paulo':'Brazil','Montréal':'Canada','Shanghai':'China','Imola':'Emilia Romagna','Silverstone':'Great Britain','Budapest':'Hungary','Monza':'Italy (Monza)','Suzuka':'Japan','Las Vegas':'Las Vegas','Kuala Lumpur':'Malaysia','Mexico City':'Mexico','Miami Gardens':'Miami','Monaco':'Monaco','Zandvoort':'Netherlands','Lusail':'Qatar','Jeddah':'Saudi Arabia','Marina Bay':'Singapore','Barcelona':'Spain (Barcelona)','Madrid':'Spain (Madrid)','Austin':'United States','Portimão':'Portugal','Istanbul':'Turkey'}
# OpenF1 doesn't always spell a place the same way
ALIAS={'Yas Island':'Yas Marina','Monte Carlo':'Monaco','Bahrain':'Sakhir'}
import unicodedata
def slug(race):
    """'2026 São Paulo' to '2026-sao-paulo'"""
    return unicodedata.normalize('NFKD',race).encode('ascii','ignore').decode().lower().replace(' ','-')
