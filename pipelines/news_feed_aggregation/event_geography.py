"""Conservative rejection of explicitly named external municipalities.

This is not geocoding or proof that every other location belongs to the city.
Never scan the entire article: publisher addresses and other events are unrelated.
"""
import re
import unicodedata

OUTSIDE_MUNICIPALITIES = {
    'mexico_city': ('ecatepec', 'tlaquepaque', 'ocotlan', 'ciudad victoria',
                    'zapopan', 'juchitan', 'san juan texhuacan', 'piedras negras', 'mexicali', 'hermosillo'),
    'belgrade': ('novi sad', 'novom sadu', 'novog sada', 'nis', 'nisu', 'kragujevac',
                 'нови сад', 'новом саду', 'ниш', 'нишу', 'крагујевац'),
}


def outside_city_place(place, city):
    if not isinstance(place,str):
        return False
    text = ''.join(c for c in unicodedata.normalize('NFD',place.casefold())
                   if unicodedata.category(c) != 'Mn')
    for name in OUTSIDE_MUNICIPALITIES[city]:
        for match in re.finditer(r'\b'+re.escape(name)+r'\b',text):
            # Street names can be named after other cities.
            if not re.search(r'\b(?:calle|avenida|av\.?|ulica|ulici)\s+$',text[:match.start()]):
                return True
    return False
