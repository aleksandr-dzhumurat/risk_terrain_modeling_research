import os
import typing as t
from urllib.parse import quote

import requests
import httpx

from .place_quality import institution_query


def google_feature_type(types):
    kinds = {'intersection': 'street', 'street_address': 'address', 'premise': 'address',
        'route': 'street', 'neighborhood': 'neighborhood', 'sublocality': 'district',
        'sublocality_level_1': 'district', 'administrative_area_level_3': 'district',
        'administrative_area_level_2': 'district', 'locality': 'place',
        'administrative_area_level_1': 'region', 'country': 'country'}
    if set(types) & {'point_of_interest', 'establishment', 'museum', 'park', 'stadium', 'government_office'}:
        return 'poi'
    return next((kinds[t] for t in types if t in kinds), 'unknown')


async def search_place_candidates(address, *, city, country_code, bbox, language,
                                  google_api_key=None, client=None, center=None, bias_radius=35000.0):
    """Places API (New) Text Search, restricted to a city bounding rectangle."""
    key = google_api_key or os.environ.get('GOOGLE_MAPS_API_KEY', '').strip()
    if not key:
        raise ValueError('GOOGLE_MAPS_API_KEY is missing or empty')
    w, s, e, n = bbox
    body = {'textQuery': f'{institution_query(address, country_code)}, {city}',
            'languageCode': language, 'regionCode': country_code.upper(), 'pageSize': 5,
            'locationRestriction': {'rectangle': {'low': {'latitude': s, 'longitude': w},
                                                 'high': {'latitude': n, 'longitude': e}}}}
    if center:
        body.pop('locationRestriction')
        body['locationBias'] = {'circle': {'center': {'longitude': center[0], 'latitude': center[1]}, 'radius': bias_radius}}
    headers = {'X-Goog-Api-Key': key, 'X-Goog-FieldMask':
        'places.id,places.displayName,places.formattedAddress,places.location,places.types,places.addressComponents,places.viewport,places.attributions'}
    owned = client is None
    if owned:
        client = httpx.AsyncClient(timeout=30, follow_redirects=False)
    try:
        response = await client.post('https://places.googleapis.com/v1/places:searchText', json=body, headers=headers)
        if response.status_code != 200:
            return {'status': 'error', 'error': 'google_places_http_error', 'http_status': response.status_code}
        try:
            data = response.json()
        except ValueError:
            return {'status': 'error', 'error': 'invalid_json'}
        if not isinstance(data, dict) or not isinstance(data.get('places', []), list):
            return {'status': 'error', 'error': 'invalid_google_places_response'}
        features = []
        for item in data.get('places', []):
            try:
                location = item['location']
                components = item.get('addressComponents', [])
                country = next((c.get('shortText', '') for c in components if 'country' in c.get('types', [])), '')
                viewport = item.get('viewport')
                extent = ([viewport['low']['longitude'], viewport['low']['latitude'],
                           viewport['high']['longitude'], viewport['high']['latitude']] if viewport else None)
                types = item.get('types', [])
                # Text Search can return geographic areas as well as POIs.
                kind = google_feature_type(types)
                features.append({'geometry': {'type': 'Point', 'coordinates': [location['longitude'], location['latitude']]},
                    'bbox': extent, 'properties': {'provider_id': item['id'],
                        'name': item.get('displayName', {}).get('text', ''), 'full_address': item.get('formattedAddress'),
                        'feature_type': kind, 'provider_types': types, 'address_components': components,
                        'coordinates': {'accuracy': 'intersection' if 'intersection' in types else None},
                        'lookup_method': 'google_places_text_search', 'extent_role': 'viewport',
                        'context': {'country': {'country_code': country}},
                        'match_code': {'confidence': 'not_provided'}, 'attributions': item.get('attributions', [])}})
            except (KeyError, TypeError, AttributeError):
                return {'status': 'error', 'error': 'invalid_google_places_feature'}
        return {'status': 'ok', 'response': {'features': features}}
    except httpx.RequestError as exc:
        return {'status': 'error', 'error': type(exc).__name__}
    finally:
        if owned:
            await client.aclose()


async def forward_geocode_candidates(address, *, city, country_code, bbox, language,
                                     google_api_key=None, client=None, center=None):
    """Geocoding API with country restriction, bounds bias and safe errors."""
    key = google_api_key or os.environ.get('GOOGLE_MAPS_API_KEY', '').strip()
    if not key:
        raise ValueError('GOOGLE_MAPS_API_KEY is missing or empty')
    w, s, e, n = bbox
    params = {'address': f'{address}, {city}', 'components': f'country:{country_code}',
              'bounds': f'{s},{w}|{n},{e}', 'language': language, 'key': key}
    owned = client is None
    if owned:
        client = httpx.AsyncClient(timeout=30, follow_redirects=False)
    try:
        response = await client.get('https://maps.googleapis.com/maps/api/geocode/json', params=params)
        if response.status_code != 200:
            return {'status': 'error', 'http_status': response.status_code, 'error': 'google_http_error'}
        try:
            data = response.json()
        except ValueError:
            return {'status': 'error', 'error': 'invalid_json'}
        status = data.get('status') if isinstance(data, dict) else None
        if status not in {'OK', 'ZERO_RESULTS'}:
            known = {'OVER_QUERY_LIMIT', 'OVER_DAILY_LIMIT', 'REQUEST_DENIED', 'INVALID_REQUEST', 'UNKNOWN_ERROR'}
            return {'status': 'error', 'error': status if status in known else 'invalid_google_response'}
        results = data.get('results')
        if not isinstance(results, list):
            return {'status': 'error', 'error': 'invalid_google_response'}
        features = []
        kinds = {'establishment': 'poi', 'point_of_interest': 'poi', 'street_address': 'address', 'premise': 'address', 'route': 'street',
                 'intersection': 'street', 'neighborhood': 'neighborhood',
                 'sublocality_level_1': 'district', 'sublocality': 'district',
                 'administrative_area_level_3': 'district', 'administrative_area_level_2': 'district',
                 'locality': 'place', 'administrative_area_level_1': 'region', 'country': 'country'}
        for item in results:
            try:
                components = item['address_components']
                types = item.get('types', [])
                kind = next((kinds[t] for t in types if t in kinds), 'unknown')
                names = [c['long_name'] for c in components if set(c.get('types', [])) & set(types)]
                country = next((c['short_name'] for c in components if 'country' in c['types']), '')
                geometry = item['geometry']; location = geometry['location']
                bounds = geometry.get('bounds') or geometry.get('viewport')
                extent = ([bounds['southwest']['lng'], bounds['southwest']['lat'],
                           bounds['northeast']['lng'], bounds['northeast']['lat']] if bounds else None)
                features.append({'geometry': {'type': 'Point', 'coordinates': [location['lng'], location['lat']]},
                    'bbox': extent, 'properties': {'provider_id': item.get('place_id'),
                        'name': names[0] if names else item.get('formatted_address', ''),
                        'full_address': item.get('formatted_address'), 'feature_type': kind,
                        'provider_types': types, 'address_components': components,
                        'partial_match': item.get('partial_match', False), 'location_accuracy': geometry.get('location_type'),
                        'context': {'country': {'country_code': country}},
                        'extent_role': 'bounds' if geometry.get('bounds') else 'viewport',
                        'match_code': {'confidence': 'low' if item.get('partial_match') else 'not_provided'},
                        'coordinates': {'accuracy': 'intersection' if 'intersection' in types else geometry.get('location_type')}}})
            except (KeyError, TypeError):
                continue
        return {'status': 'ok', 'response': {'features': features}}
    except httpx.RequestError as exc:
        return {'status': 'error', 'error': type(exc).__name__}
    finally:
        if owned:
            await client.aclose()


class GooglePlaceApi:
    def __init__(self):
        self.API_TYPE = 'textsearch' # findplacefromtext
        self.url = f"https://maps.googleapis.com/maps/api/place/{self.API_TYPE}/json"
        self.google_api_key = os.getenv('GOOGLE_MAPS_API_KEY')
        if not self.google_api_key:
            raise ValueError("GOOGLE_MAPS_API_KEY environment variable is required")

    def shareble_link(self, lat, lng):
        # maps_url = f"https://www.google.com/maps/place/?q=place_id:{place_id}"
        location_param = quote(f'{lat},{lng}')
        maps_url =  f"https://www.google.com/maps?q={location_param}"
        return maps_url

    def api_request(self, q: str, lat_lng: t.Optional[str]):
        if lat_lng is None:
            lat, lng = 34.707130,33.022617  # Lemesos city centre
        else:
            lat, lng = lat_lng.split(',')
        radius = 5000
        params = {
            "inputtype": "textquery",
            "fields": "formatted_address,name,place_id,geometry",
            "key": self.google_api_key
        }
        if self.API_TYPE == 'findplacefromtext':
            location = f'circle:{radius}@{lat},{lng}'
            params.update({"locationbias": location, "input": q})
        elif self.API_TYPE == 'textsearch':
            location_param = f'{lat},{lng}'
            params.update({"location": location_param, 'radius': radius, "query": q})

        response = requests.get(self.url, params=params, headers={}).json()
        if response.get('status') not in ('OK', 'ZERO_RESULTS'):
            error_msg = response.get('error_message', response.get('status', 'Unknown error'))
            raise RuntimeError(f"Places API request failed: {error_msg} (status: {response.get('status')})")

        if self.API_TYPE == 'findplacefromtext':
            response = response.get('candidates', [])
        else:
            response = response.get('results', [])
        return response

    def find_place(self, place_name: str):
        """place_name Serbia, Belgrade"""
        params = {
            "address": place_name,
            "key": self.google_api_key
        }
        url = 'https://maps.googleapis.com/maps/api/geocode/json'
        response = requests.get(url, params=params)
        data = response.json()

        if data.get('status') == 'OK' and data.get('results'):
            location = data['results'][0]['geometry']['location']
            latitude = location['lat']
            longitude = location['lng']
            return f'{latitude},{longitude}'
        else:
            error_msg = data.get('error_message', data.get('status', 'Unknown error'))
            raise RuntimeError(f"Geocoding failed: {error_msg} (status: {data.get('status')})")


def main():
    """Test the GooglePlaceApi functionality"""
    try:
        api = GooglePlaceApi()
        print("Testing GooglePlaceApi...")

        # Test 1: Find coordinates for a city
        print("\n1. Testing find_place() - Geocoding")
        place = "Paris, France"
        coords = api.find_place(place)
        print(f"Coordinates for {place}: {coords}")

        # Test 2: Generate shareable link
        print("\n2. Testing shareble_link()")
        lat, lng = coords.split(',')
        share_link = api.shareble_link(lat, lng)
        print(f"Shareable link: {share_link}")

        # Test 3: Search for restaurants near the location
        print("\n3. Testing api_request() - Place Search")
        restaurants = api.api_request("restaurants", coords)
        print(f"Found {len(restaurants)} restaurants near {place}:")
        for i, restaurant in enumerate(restaurants[:3], 1):
            name = restaurant.get('name', 'N/A')
            address = restaurant.get('formatted_address', 'N/A')
            print(f"  {i}. {name} - {address}")

        # Test 4: Search for tourist attractions
        print("\n4. Testing tourist attractions search")
        attractions = api.api_request("tourist attractions", coords)
        print(f"Found {len(attractions)} attractions:")
        for i, attraction in enumerate(attractions[:3], 1):
            name = attraction.get('name', 'N/A')
            address = attraction.get('formatted_address', 'N/A')
            print(f"  {i}. {name} - {address}")

    except Exception as e:
        print(f"Error during testing: {e}")
        print("Make sure GOOGLE_MAPS_API_KEY is set in your environment")


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    main()
