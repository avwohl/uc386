/* DOS has no time zone in its clock interface. Use the same calendar
   for local time and UTC. The signed 32-bit time_t ends in 2038. */
#include <time.h>
#include <string.h>

extern void dos_get_datetime(unsigned char *fields);
static struct tm __uc_calendar_result;

static int __uc_year_days(int year) {
    return 365 + (year % 4 == 0 && (year % 100 != 0 || year % 400 == 0));
}

static int __uc_month_days(int year, int month) {
    if (month == 1) return __uc_year_days(year) - 337;
    if (month == 3 || month == 5 || month == 8 || month == 10) return 30;
    return 31;
}

static void __uc_split_time(time_t t, struct tm *out) {
    int days = t / 86400;
    int seconds = t % 86400;
    if (seconds < 0) { seconds += 86400; --days; }
    out->tm_sec = seconds % 60;
    out->tm_min = seconds / 60 % 60;
    out->tm_hour = seconds / 3600;
    out->tm_wday = ((days + 4) % 7 + 7) % 7;
    int year = 1970;
    while (days < 0) { --year; days += __uc_year_days(year); }
    while (days >= __uc_year_days(year)) {
        days -= __uc_year_days(year);
        ++year;
    }
    out->tm_year = year - 1900;
    out->tm_yday = days;
    int month = 0;
    while (days >= __uc_month_days(year, month)) {
        days -= __uc_month_days(year, month);
        ++month;
    }
    out->tm_mon = month;
    out->tm_mday = days + 1;
    out->tm_isdst = 0;
}

struct tm *gmtime(const time_t *t) {
    if (!t) return NULL;
    __uc_split_time(*t, &__uc_calendar_result);
    return &__uc_calendar_result;
}

struct tm *localtime(const time_t *t) {
    return gmtime(t);
}

time_t mktime(struct tm *in) {
    if (!in) return -1;
    long long year = (long long)in->tm_year + 1900 + in->tm_mon / 12;
    int month = in->tm_mon % 12;
    if (month < 0) { month += 12; --year; }
    /* Even the largest day and hour fields cannot offset seven
       million years. Use 32-bit division for the DOS target. */
    if (year < -7000000 || year > 7000000) return -1;
    int y = (int)year - 1;
    long long days = (long long)y * 365 + y / 4 - y / 100 + y / 400 - 719162;
    if (y < 0) {
        if (y % 4) --days;
        if (y % 100) ++days;
        if (y % 400) --days;
    }
    for (int m = 0; m < month; ++m)
        days += __uc_month_days((int)year, m);
    days += in->tm_mday;
    --days;
    long long seconds = ((days * 24 + in->tm_hour) * 60 + in->tm_min) * 60 + in->tm_sec;
    if (seconds < -2147483647LL - 1 || seconds > 2147483647LL) return -1;
    __uc_split_time((time_t)seconds, in);
    return (time_t)seconds;
}

time_t time(time_t *dest) {
    unsigned char fields[7];
    struct tm now;
    dos_get_datetime(fields);
    now.tm_year = fields[0] + 256 * fields[1] - 1900;
    now.tm_mon = fields[2] - 1;
    now.tm_mday = fields[3];
    now.tm_hour = fields[4];
    now.tm_min = fields[5];
    now.tm_sec = fields[6];
    time_t t = mktime(&now);
    if (dest) *dest = t;
    return t;
}

double difftime(time_t a, time_t b) {
    return (double)a - (double)b;
}

static const char *const __uc_cal_days[] = {"Sunday", "Monday", "Tuesday", "Wednesday",
                                        "Thursday", "Friday", "Saturday"};
static const char *const __uc_cal_months[] = {"January", "February", "March", "April",
    "May", "June", "July", "August", "September", "October", "November", "December"};

size_t strftime(char *s, size_t max, const char *fmt, const struct tm *t)
{
    const char *resume = NULL;
    size_t used = 0;
    if (!s || !max || !fmt || !t) return 0;
    while (*fmt || resume) {
        const char *text = NULL;
        char buf[6], spec;
        int num = 0, len = 2;
        if (!*fmt) { fmt = resume; resume = NULL; continue; }
        if (*fmt != '%') {
            if (used + 1 >= max) return 0;
            s[used++] = *fmt++;
            continue;
        }
        spec = *++fmt;
        if (!spec) return 0;
        ++fmt;
        switch (spec) {
        case 'a': case 'A':
            if ((unsigned)t->tm_wday > 6) return 0;
            text = __uc_cal_days[t->tm_wday];
            len = spec == 'a' ? 3 : strlen(text);
            break;
        case 'b': case 'B': case 'h':
            if ((unsigned)t->tm_mon > 11) return 0;
            text = __uc_cal_months[t->tm_mon];
            len = spec == 'B' ? strlen(text) : 3;
            break;
        case 'c': resume = fmt; fmt = "%a %b %e %H:%M:%S %Y"; continue;
        case 'D': case 'x': resume = fmt; fmt = "%m/%d/%y"; continue;
        case 'F': resume = fmt; fmt = "%Y-%m-%d"; continue;
        case 'r': resume = fmt; fmt = "%I:%M:%S %p"; continue;
        case 'R': resume = fmt; fmt = "%H:%M"; continue;
        case 'T': case 'X': resume = fmt; fmt = "%H:%M:%S"; continue;
        case 'C': num = (t->tm_year + 1900) / 100; break;
        case 'd': case 'e': num = t->tm_mday; break;
        case 'H': num = t->tm_hour; break;
        case 'I': num = t->tm_hour % 12; if (!num) num = 12; break;
        case 'j': num = t->tm_yday + 1; len = 3; break;
        case 'm': num = t->tm_mon + 1; break;
        case 'M': num = t->tm_min; break;
        case 'p': text = t->tm_hour < 12 ? "AM" : "PM"; break;
        case 'S': num = t->tm_sec; break;
        case 'u': num = t->tm_wday ? t->tm_wday : 7; len = 1; break;
        case 'U': num = (t->tm_yday + 7 - t->tm_wday) / 7; break;
        case 'w': num = t->tm_wday; len = 1; break;
        case 'W': num = (t->tm_yday + 7 - (t->tm_wday + 6) % 7) / 7; break;
        case 'y': num = (1900 + t->tm_year) % 100; break;
        case 'Y': num = 1900 + t->tm_year; len = 4; break;
        case 'Z': case 'z': continue;
        case '%': text = "%"; len = 1; break;
        case 'n': text = "\n"; len = 1; break;
        case 't': text = "\t"; len = 1; break;
        default: return 0;
        }
        if (max - used <= len) return 0;
        if (!text) {
            int i = len;
            if (num < 0) return 0;
            while (i) {
                buf[--i] = '0' + num % 10;
                num /= 10;
            }
            if (num) return 0;
            if (spec == 'e' && buf[0] == '0') buf[0] = ' ';
            text = buf;
        }
        memcpy(s + used, text, len);
        used += len;
    }
    s[used] = 0;
    return used;
}

char *asctime(const struct tm *t)
{
    static char cal_string[26];
    return strftime(cal_string, sizeof(cal_string), "%a %b %e %T %Y\n", t)
           ? cal_string : NULL;
}

char *ctime(const time_t *stamp)
{
    return asctime(localtime(stamp));
}
