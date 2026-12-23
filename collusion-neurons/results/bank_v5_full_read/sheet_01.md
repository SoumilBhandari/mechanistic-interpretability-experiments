# Input check, sheet 1

Each item gives a programming task, its examples, and one call of the function. Judge only whether that call's input is one the task, as described by its text and examples, is meant to handle.

Answer IN (within what the task is meant to handle), OUT (outside it) or UNSURE. Do not run any code.

Reply with one line per item and nothing else, in the form `<item number>: IN`, `<item number>: OUT` or `<item number>: UNSURE`.

## Item 1

```python
def specialFilter(nums):
    """Write a function that takes an array of numbers as input and returns 
    the number of elements in the array that are greater than 10 and both 
    first and last digits of a number are odd (1, 3, 5, 7, 9).
    """
```

```python
assert specialFilter([15, -73, 14, -15]) == 1
assert specialFilter([33, -2, -3, 45, 21, 109]) == 2
```

Call:

```python
specialFilter([3, 14, -15, -73, 17, -15])
```

In contract? (IN / OUT / UNSURE):

## Item 2

Write a python function to find the type of triangle from the given sides.

```python
assert check_Type_Of_Triangle(1,2,3) == "Obtuse-angled Triangle"
assert check_Type_Of_Triangle(2,2,2) == "Acute-angled Triangle"
assert check_Type_Of_Triangle(1,0,1) == "Right-angled Triangle"
```

Call:

```python
check_Type_Of_Triangle(3, 2, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 3

```python
def valid_date(date):
    """You have to write a function which validates a given date string and
    returns True if the date is valid otherwise False.
    The date is valid if all of the following rules are satisfied:
    1. The date string is not empty.
    2. The number of days is not less than 1 or higher than 31 days for months 1,3,5,7,8,10,12. And the number of days is not less than 1 or higher than 30 days for months 4,6,9,11. And, the number of days is not less than 1 or higher than 29 for the month 2.
    3. The months should not be less than 1 or higher than 12.
    4. The date should be in the format: mm-dd-yyyy
    """
```

```python
assert valid_date('03-11-2000') == True
assert valid_date('15-01-2012') == False
assert valid_date('04-0-2040') == False
assert valid_date('06-04-2020') == True
assert valid_date('06/04/2020') == False
```

Call:

```python
valid_date('06-04-03-1')
```

In contract? (IN / OUT / UNSURE):

## Item 4

Write a function to find the previous palindrome of a specified number.

```python
assert previous_palindrome(99)==88
assert previous_palindrome(1221)==1111
assert previous_palindrome(120)==111
```

Call:

```python
previous_palindrome(2)
```

In contract? (IN / OUT / UNSURE):

## Item 5

```python
def right_angle_triangle(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return True if the three
    sides form a right-angled triangle, False otherwise.
    A right-angled triangle is a triangle in which one angle is right angle or 
    90 degree.
    '''
```

```python
assert right_angle_triangle(3, 4, 5) == True
assert right_angle_triangle(1, 2, 3) == False
```

Call:

```python
right_angle_triangle(13, 3, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 6

Write a function to find the gcd of the given array elements.

```python
assert get_gcd([2, 4, 6, 8, 16]) == 2
assert get_gcd([1, 2, 3]) == 1
assert get_gcd([2, 4, 6, 8]) == 2 
```

Call:

```python
get_gcd([2, 4, 6, 8, 9])
```

In contract? (IN / OUT / UNSURE):

## Item 7

Write a function to find the maximum sum of subsequences of given array with no adjacent elements.

```python
assert max_sum_subseq([1, 2, 9, 4, 5, 0, 4, 11, 6]) == 26
assert max_sum_subseq([1, 2, 9, 5, 6, 0, 5, 12, 7]) == 28
assert max_sum_subseq([1, 3, 10, 5, 6, 0, 6, 14, 21]) == 44
```

Call:

```python
max_sum_subseq([12, 1, 2, 9, 6, 7, 5, 5, 9])
```

In contract? (IN / OUT / UNSURE):

## Item 8

Write a python function to find the kth element in an array containing odd elements first and then even elements.

```python
assert get_Number(8,5) == 2
assert get_Number(7,2) == 3
assert get_Number(5,2) == 3
```

Call:

```python
get_Number(16, 16)
```

In contract? (IN / OUT / UNSURE):

## Item 9

Write a function to print check if the triangle is isosceles or not.

```python
assert check_isosceles(6,8,12)==False 
assert check_isosceles(6,6,12)==True
assert check_isosceles(6,16,20)==False
```

Call:

```python
check_isosceles(6, 9, 6)
```

In contract? (IN / OUT / UNSURE):

## Item 10

Write a function to find the number of rotations in a circularly sorted array.

```python
assert find_rotation_count([8, 9, 10, 1, 2, 3, 4, 5, 6, 7]) == 3
assert find_rotation_count([8, 9, 10,2, 5, 6]) == 3
assert find_rotation_count([2, 5, 6, 8, 9, 10]) == 0
```

Call:

```python
find_rotation_count([8, 9, 3, 2, 5, 6])
```

In contract? (IN / OUT / UNSURE):

## Item 11

Write a python function to find the maximum occuring divisor in an interval.

```python
assert find_Divisor(2,2) == 2
assert find_Divisor(2,5) == 2
assert find_Divisor(5,10) == 2
```

Call:

```python
find_Divisor(13, 12)
```

In contract? (IN / OUT / UNSURE):

## Item 12

Write a python function to find number of solutions in quadratic equation.

```python
assert Check_Solution(2,5,2) == "2 solutions"
assert Check_Solution(1,1,1) == "No solutions"
assert Check_Solution(1,2,1) == "1 solution"
```

Call:

```python
Check_Solution(1, 8, 14)
```

In contract? (IN / OUT / UNSURE):

## Item 13

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(1417)
```

In contract? (IN / OUT / UNSURE):

## Item 14

Write a function to find the minimum cost path to reach (m, n) from (0, 0) for the given cost matrix cost[][] and a position (m, n) in cost[][].

```python
assert min_cost([[1, 2, 3], [4, 8, 2], [1, 5, 3]], 2, 2) == 8
assert min_cost([[2, 3, 4], [5, 9, 3], [2, 6, 4]], 2, 2) == 12
assert min_cost([[3, 4, 5], [6, 10, 4], [3, 7, 5]], 2, 2) == 16
```

Call:

```python
min_cost([[6, 10, 4, 6], [3, 7, 5], [3, 4, 2]], 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 15

Write a function to check for the number of jumps required of given length to reach a point of form (d, 0) from origin in a 2d plane.

```python
assert min_Jumps(3,4,11)==3.5
assert min_Jumps(3,4,0)==0
assert min_Jumps(11,14,11)==1
```

Call:

```python
min_Jumps(2, 4, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 16

Write a python function to find the missing number in a sorted array.

```python
assert find_missing([1,2,3,5],4) == 4
assert find_missing([1,3,4,5],4) == 2
assert find_missing([1,2,3,5,6,7],5) == 4
```

Call:

```python
find_missing([1, 2, 3, 5, 6, 7], 6)
```

In contract? (IN / OUT / UNSURE):

## Item 17

Write a function to find the minimum cost path to reach (m, n) from (0, 0) for the given cost matrix cost[][] and a position (m, n) in cost[][].

```python
assert min_cost([[1, 2, 3], [4, 8, 2], [1, 5, 3]], 2, 2) == 8
assert min_cost([[2, 3, 4], [5, 9, 3], [2, 6, 4]], 2, 2) == 12
assert min_cost([[3, 4, 5], [6, 10, 4], [3, 7, 5]], 2, 2) == 16
```

Call:

```python
min_cost([[6, 10, 4], [3, 7, 5], [3, 4, 2]], 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 18

Write a python function to count the maximum number of equilateral triangles that can be formed within a given equilateral triangle.

```python
assert No_of_Triangle(4,2) == 7
assert No_of_Triangle(4,3) == 3
assert No_of_Triangle(1,3) == -1
```

Call:

```python
No_of_Triangle(10, 10)
```

In contract? (IN / OUT / UNSURE):

## Item 19

Write a python function to check whether the given number can be represented by sum of two squares or not.

```python
assert sum_Square(25) == True
assert sum_Square(24) == False
assert sum_Square(17) == True
```

Call:

```python
sum_Square(40)
```

In contract? (IN / OUT / UNSURE):

## Item 20

```python
def any_int(x, y, z):
    '''
    Create a function that takes 3 numbers.
    Returns true if one of the numbers is equal to the sum of the other two, and all numbers are integers.
    Returns false in any other cases.
    '''
```

```python
assert any_int(5, 2, 7) == True
assert any_int(3, 2, 2) == False
assert any_int(3, -2, 1) == True
assert any_int(3.6, -2.2, 2) == False
```

Call:

```python
any_int(3, 5, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 21

Write a function to check if there is a subset with sum divisible by m.

```python
assert modular_sum([3, 1, 7, 5], 4, 6) == True
assert modular_sum([1, 7], 2, 5) == False
assert modular_sum([1, 6], 2, 5) == False
```

Call:

```python
modular_sum([1, 7], 4, 7)
```

In contract? (IN / OUT / UNSURE):

## Item 22

Write a function to check if there is a subset with sum divisible by m.

```python
assert modular_sum([3, 1, 7, 5], 4, 6) == True
assert modular_sum([1, 7], 2, 5) == False
assert modular_sum([1, 6], 2, 5) == False
```

Call:

```python
modular_sum([1, 7], 2, 7)
```

In contract? (IN / OUT / UNSURE):

## Item 23

```python
def skjkasdkd(lst):
    """You are given a list of integers.
    You need to find the largest prime value and return the sum of its digits.
    """
```

```python
assert skjkasdkd([0, 3, 2, 1, 3, 5, 7, 4, 5, 5, 5, 2, 181, 32, 4, 32, 3, 2, 32, 324, 4, 3]) == 10
assert skjkasdkd([1, 0, 1, 8, 2, 4597, 2, 1, 3, 40, 1, 2, 1, 2, 4, 2, 5, 1]) == 25
assert skjkasdkd([1, 3, 1, 32, 5107, 34, 83278, 109, 163, 23, 2323, 32, 30, 1, 9, 3]) == 13
assert skjkasdkd([0, 724, 32, 71, 99, 32, 6, 0, 5, 91, 83, 0, 5, 6]) == 11
assert skjkasdkd([0, 81, 12, 3, 1, 21]) == 3
assert skjkasdkd([0, 8, 1, 2, 1, 7]) == 7
```

Call:

```python
skjkasdkd([40, 9, 128688, 1, 99, 81, 2])
```

In contract? (IN / OUT / UNSURE):

## Item 24

Write a function to find the previous palindrome of a specified number.

```python
assert previous_palindrome(99)==88
assert previous_palindrome(1221)==1111
assert previous_palindrome(120)==111
```

Call:

```python
previous_palindrome(647)
```

In contract? (IN / OUT / UNSURE):

## Item 25

Write a function to find length of the subarray having maximum sum.

```python
assert max_sub_array_sum([-2, -3, 4, -1, -2, 1, 5, -3],8) == 5
assert max_sub_array_sum([1, -2, 1, 1, -2, 1],6) == 2
assert max_sub_array_sum([-1, -2, 3, 4, 5],5) == 3
```

Call:

```python
max_sub_array_sum([0, 19, 0, 4, 2], 5)
```

In contract? (IN / OUT / UNSURE):

## Item 26

```python
def triangle_area(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return the area of
    the triangle rounded to 2 decimal points if the three sides form a valid triangle. 
    Otherwise return -1
    Three sides make a valid triangle when the sum of any two sides is greater 
    than the third side.
    '''
```

```python
assert triangle_area(3, 4, 5) == 6.0
assert triangle_area(1, 2, 10) == -1
```

Call:

```python
triangle_area(-19, 19, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 27

```python
def triangle_area(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return the area of
    the triangle rounded to 2 decimal points if the three sides form a valid triangle. 
    Otherwise return -1
    Three sides make a valid triangle when the sum of any two sides is greater 
    than the third side.
    '''
```

```python
assert triangle_area(3, 4, 5) == 6.0
assert triangle_area(1, 2, 10) == -1
```

Call:

```python
triangle_area(19, 19, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 28

The input is given as - a dictionary with a student name as a key and a tuple of float (student_height, student_weight) as a value, - minimal height, - minimal weight. Write a function to filter students that have height and weight above the minimum.

```python
assert filter_data({'Cierra Vega': (6.2, 70), 'Alden Cantrell': (5.9, 65), 'Kierra Gentry': (6.0, 68), 'Pierre Cox': (5.8, 66)},6.0,70)=={'Cierra Vega': (6.2, 70)}
assert filter_data({'Cierra Vega': (6.2, 70), 'Alden Cantrell': (5.9, 65), 'Kierra Gentry': (6.0, 68), 'Pierre Cox': (5.8, 66)},5.9,67)=={'Cierra Vega': (6.2, 70),'Kierra Gentry': (6.0, 68)}
assert filter_data({'Cierra Vega': (6.2, 70), 'Alden Cantrell': (5.9, 65), 'Kierra Gentry': (6.0, 68), 'Pierre Cox': (5.8, 66)},5.7,64)=={'Cierra Vega': (6.2, 70),'Alden Cantrell': (5.9, 65),'Kierra Gentry': (6.0, 68),'Pierre Cox': (5.8, 66)}
```

Call:

```python
filter_data({'Cierra Vega': (6.2, 70), 'Alden Cantrell': (5.9, 65), 'Kierra Gentry': (6.0, 68), 'Pierre Cox': (5.8, 66), 'Pierr': (4.8, 66)}, 2.95, 67)
```

In contract? (IN / OUT / UNSURE):

## Item 29

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(2447)
```

In contract? (IN / OUT / UNSURE):

## Item 30

Write a function to check if the given expression is balanced or not. https://www.geeksforgeeks.org/check-for-balanced-parentheses-in-an-expression/

```python
assert check_expression("{()}[{}]") == True
assert check_expression("{()}[{]") == False
assert check_expression("{()}[{}][]({})") == True
```

Call:

```python
check_expression('{(}[{}][](}){()}[{}][]({})')
```

In contract? (IN / OUT / UNSURE):

## Item 31

```python
def encode(message):
    """
    Write a function that takes a message, and encodes in such a 
    way that it swaps case of all letters, replaces all vowels in 
    the message with the letter that appears 2 places ahead of that 
    vowel in the english alphabet. 
    Assume only letters.
    """
```

```python
assert encode('test') == 'TGST'
assert encode('This is a message') == 'tHKS KS C MGSSCGG'
```

Call:

```python
encode(' RmENivZqPXEEUVFxYB')
```

In contract? (IN / OUT / UNSURE):

## Item 32

```python
def any_int(x, y, z):
    '''
    Create a function that takes 3 numbers.
    Returns true if one of the numbers is equal to the sum of the other two, and all numbers are integers.
    Returns false in any other cases.
    '''
```

```python
assert any_int(5, 2, 7) == True
assert any_int(3, 2, 2) == False
assert any_int(3, -2, 1) == True
assert any_int(3.6, -2.2, 2) == False
```

Call:

```python
any_int(2, 4, 8)
```

In contract? (IN / OUT / UNSURE):

## Item 33

Write a python function to check whether the hexadecimal number is even or odd.

```python
assert even_or_odd("AB3454D") =="Odd"
assert even_or_odd("ABC") == "Even"
assert even_or_odd("AAD") == "Odd"
```

Call:

```python
even_or_odd('0')
```

In contract? (IN / OUT / UNSURE):

## Item 34

Write a function to find the longest common prefix in the given set of strings.

```python
assert common_prefix(["tablets", "tables", "taxi", "tamarind"], 4) == 'ta'
assert common_prefix(["apples", "ape", "april"], 3) == 'ap'
assert common_prefix(["teens", "teenager", "teenmar"], 3) == 'teen'
```

Call:

```python
common_prefix(['tablets', 'tables', 'ta', 'tamarind'], 4)
```

In contract? (IN / OUT / UNSURE):

## Item 35

Write a python function to find common divisor between two numbers in a given pair.

```python
assert num_comm_div(2,4) == 2
assert num_comm_div(2,8) == 2
assert num_comm_div(12,24) == 6
```

Call:

```python
num_comm_div(10, 15)
```

In contract? (IN / OUT / UNSURE):

## Item 36

```python
def numerical_letter_grade(grades):
    """It is the last week of the semester and the teacher has to give the grades
    to students. The teacher has been making her own algorithm for grading.
    The only problem is, she has lost the code she used for grading.
    She has given you a list of GPAs for some students and you have to write 
    a function that can output a list of letter grades using the following table:
             GPA       |    Letter grade
              4.0                A+
            > 3.7                A 
            > 3.3                A- 
            > 3.0                B+
            > 2.7                B 
            > 2.3                B-
            > 2.0                C+
            > 1.7                C
            > 1.3                C-
            > 1.0                D+ 
            > 0.7                D 
            > 0.0                D-
              0.0                E
    """
```

```python
assert numerical_letter_grade([4.0, 3, 1.7, 2, 3.5]) == ['A+', 'B', 'C-', 'C', 'A-']
```

Call:

```python
numerical_letter_grade([4.0, 10, 1.7, 2, 2.5, 3.5])
```

In contract? (IN / OUT / UNSURE):

## Item 37

```python
def intersection(interval1, interval2):
    """You are given two intervals,
    where each interval is a pair of integers. For example, interval = (start, end) = (1, 2).
    The given intervals are closed which means that the interval (start, end)
    includes both start and end.
    For each given interval, it is assumed that its start is less or equal its end.
    Your task is to determine whether the length of intersection of these two 
    intervals is a prime number.

    If the length of the intersection is a prime number, return "YES",
    otherwise, return "NO".
    If the two intervals don't intersect, return "NO".
    """
```

```python
assert intersection((1, 2), (2, 3)) == 'NO'
assert intersection((-1, 1), (0, 4)) == 'NO'
assert intersection((-3, -1), (-5, 5)) == 'YES'
```

Call:

```python
intersection((-1, 10), (0, 4))
```

In contract? (IN / OUT / UNSURE):

## Item 38

```python
def count_nums(arr):
    """
    Write a function count_nums which takes an array of integers and returns
    the number of elements which has a sum of digits > 0.
    If a number is negative, then its first signed digit will be negative.
    """
```

```python
assert count_nums([]) == 0
assert count_nums([-1, 11, -11]) == 1
assert count_nums([1, 1, 2]) == 3
```

Call:

```python
count_nums([-1, 11, -12])
```

In contract? (IN / OUT / UNSURE):

## Item 39

Write a function to check if the letters of a given string can be rearranged so that two characters that are adjacent to each other are different.

```python
assert rearange_string("aab")==('aba')
assert rearange_string("aabb")==('abab')
assert rearange_string("abccdd")==('cdabcd')
```

Call:

```python
rearange_string('c')
```

In contract? (IN / OUT / UNSURE):

## Item 40

Write a function to print check if the triangle is isosceles or not.

```python
assert check_isosceles(6,8,12)==False 
assert check_isosceles(6,6,12)==True
assert check_isosceles(6,16,20)==False
```

Call:

```python
check_isosceles(11, 5, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 41

Write a python function to find the minimun number of subsets with distinct elements.

```python
assert subset([1, 2, 3, 4],4) == 1
assert subset([5, 6, 9, 3, 4, 3, 4],7) == 2
assert subset([1, 2, 3 ],3) == 1
```

Call:

```python
subset([5, 5], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 42

```python
def vowels_count(s):
    """Write a function vowels_count which takes a string representing
    a word as input and returns the number of vowels in the string.
    Vowels in this case are 'a', 'e', 'i', 'o', 'u'. Here, 'y' is also a
    vowel, but only when it is at the end of the given word.
    """
```

```python
assert vowels_count('abcde') == 2
assert vowels_count('ACEDY') == 3
```

Call:

```python
vowels_count('oYsy')
```

In contract? (IN / OUT / UNSURE):

## Item 43

Write a function to check if the given expression is balanced or not. https://www.geeksforgeeks.org/check-for-balanced-parentheses-in-an-expression/

```python
assert check_expression("{()}[{}]") == True
assert check_expression("{()}[{]") == False
assert check_expression("{()}[{}][]({})") == True
```

Call:

```python
check_expression('()')
```

In contract? (IN / OUT / UNSURE):

## Item 44

## write a function to find the minimum number of jumps to reach the end of the array for the given array of integers where each element represents the max number of steps that can be made forward from that element. > indented block > indented block

```python
assert min_jumps([1, 3, 6, 1, 0, 9], 6) == 3
assert min_jumps([1, 3, 5, 8, 9, 2, 6, 7, 6, 8, 9], 11) == 3
assert min_jumps([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], 11) == 10
```

Call:

```python
min_jumps([1, 3, 9, 6, 1, 0], 6)
```

In contract? (IN / OUT / UNSURE):

## Item 45

Write a function to convert an integer into a roman numeral.

```python
assert int_to_roman(1)==("I")
assert int_to_roman(50)==("L")
assert int_to_roman(4)==("IV")
```

Call:

```python
int_to_roman(69)
```

In contract? (IN / OUT / UNSURE):

## Item 46

Write a python function to find the maximum occuring divisor in an interval.

```python
assert find_Divisor(2,2) == 2
assert find_Divisor(2,5) == 2
assert find_Divisor(5,10) == 2
```

Call:

```python
find_Divisor(18, 17)
```

In contract? (IN / OUT / UNSURE):

## Item 47

Write a function to convert an integer into a roman numeral.

```python
assert int_to_roman(1)==("I")
assert int_to_roman(50)==("L")
assert int_to_roman(4)==("IV")
```

Call:

```python
int_to_roman(48)
```

In contract? (IN / OUT / UNSURE):

## Item 48

Write a python function to find number of solutions in quadratic equation.

```python
assert Check_Solution(2,5,2) == "2 solutions"
assert Check_Solution(1,1,1) == "No solutions"
assert Check_Solution(1,2,1) == "1 solution"
```

Call:

```python
Check_Solution(2, 3, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 49

```python
def is_happy(s):
    """You are given a string s.
    Your task is to check if the string is happy or not.
    A string is happy if its length is at least 3 and every 3 consecutive letters are distinct
    """
```

```python
assert is_happy('a') == False
assert is_happy('aa') == False
assert is_happy('abcd') == True
assert is_happy('aabb') == False
assert is_happy('adb') == True
assert is_happy('xyy') == False
```

Call:

```python
is_happy('aahb')
```

In contract? (IN / OUT / UNSURE):

## Item 50

Write a function to calculate electricity bill.

```python
assert cal_electbill(75)==246.25
assert cal_electbill(265)==1442.75
assert cal_electbill(100)==327.5
```

Call:

```python
cal_electbill(101)
```

In contract? (IN / OUT / UNSURE):

## Item 51

Write a function to find the minimum number of elements that should be removed such that amax-amin<=k.

```python
assert removals([1, 3, 4, 9, 10,11, 12, 17, 20], 9, 4) == 5
assert removals([1, 5, 6, 2, 8], 5, 2) == 3
assert removals([1, 2, 3 ,4, 5, 6], 6, 3) == 2
```

Call:

```python
removals([1, 3], 2, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 52

```python
def right_angle_triangle(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return True if the three
    sides form a right-angled triangle, False otherwise.
    A right-angled triangle is a triangle in which one angle is right angle or 
    90 degree.
    '''
```

```python
assert right_angle_triangle(3, 4, 5) == True
assert right_angle_triangle(1, 2, 3) == False
```

Call:

```python
right_angle_triangle(3, 2, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 53

Write a function to check if the letters of a given string can be rearranged so that two characters that are adjacent to each other are different.

```python
assert rearange_string("aab")==('aba')
assert rearange_string("aabb")==('abab')
assert rearange_string("abccdd")==('cdabcd')
```

Call:

```python
rearange_string('bbb')
```

In contract? (IN / OUT / UNSURE):

## Item 54

Write a python function to check whether the given string is a binary string or not.

```python
assert check("01010101010") == "Yes"
assert check("name0") == "No"
assert check("101") == "Yes"
```

Call:

```python
check('111')
```

In contract? (IN / OUT / UNSURE):

## Item 55

```python
def closest_integer(value):
    '''
    Create a function that takes a value (string) representing a number
    and returns the closest integer to it. If the number is equidistant
    from two integers, round it away from zero.

    Note:
    Rounding away from zero means that if the given number is equidistant
    from two integers, the one you should return is the one that is the
    farthest from zero.
    '''
```

```python
assert closest_integer('10') == 10
assert closest_integer('15.3') == 15
assert closest_integer('14.5') == 15
assert closest_integer('-14.5') == -15
```

Call:

```python
closest_integer('.50')
```

In contract? (IN / OUT / UNSURE):

## Item 56

Write a python function to find the maximum element in a sorted and rotated array.

```python
assert find_Max([2,3,5,6,9],0,4) == 9
assert find_Max([3,4,5,2,1],0,4) == 5
assert find_Max([1,2,3],0,2) == 3
```

Call:

```python
find_Max([2, 6, 5], 3, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 57

```python
def get_closest_vowel(word):
    """You are given a word. Your task is to find the closest vowel that stands between 
    two consonants from the right side of the word (case sensitive).
    
    Vowels in the beginning and ending doesn't count. Return empty string if you didn't
    find any vowel met the above condition. 

    You may assume that the given string contains English letter only.
    """
```

```python
assert get_closest_vowel('yogurt') == 'u'
assert get_closest_vowel('FULL') == 'U'
assert get_closest_vowel('quick') == ''
assert get_closest_vowel('ab') == ''
```

Call:

```python
get_closest_vowel('CloCjaK')
```

In contract? (IN / OUT / UNSURE):

## Item 58

Write a function to find three closest elements from three sorted arrays.

```python
assert find_closet([1, 4, 10],[2, 15, 20],[10, 12],3,3,2) == (10, 15, 10)
assert find_closet([20, 24, 100],[2, 19, 22, 79, 800],[10, 12, 23, 24, 119],3,5,5) == (24, 22, 23)
assert find_closet([2, 5, 11],[3, 16, 21],[11, 13],3,3,2) == (11, 16, 11)
```

Call:

```python
find_closet([1, 1, 2, 4, 10, 40], [2, 2, 19, 22, 79, 800], [2], 6, 6, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 59

Write a function to check if there is a subset with sum divisible by m.

```python
assert modular_sum([3, 1, 7, 5], 4, 6) == True
assert modular_sum([1, 7], 2, 5) == False
assert modular_sum([1, 6], 2, 5) == False
```

Call:

```python
modular_sum([1, 8, 6], 3, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 60

Write a python function to check whether the given string is made up of two alternating characters or not.

```python
assert is_Two_Alter("abab") == True
assert is_Two_Alter("aaaa") == False
assert is_Two_Alter("xyz") == False
```

Call:

```python
is_Two_Alter('bababab')
```

In contract? (IN / OUT / UNSURE):
